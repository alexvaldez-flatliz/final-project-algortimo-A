"""Interfaz de alto nivel: ejecuta los kernels y devuelve métricas."""
from dataclasses import dataclass, field
import time

import numba
import numpy as np

from . import astar as K
from .graph import Graph
from .timing import tsc_hz


@dataclass
class Result:
    algo: str
    P: int
    m: float                # nodos por hilo y ronda (promedio si es adaptativo)
    cost: float
    expanded: int
    reopened: int
    generated: int
    rounds: int
    time_s: float           # tiempo de pared del kernel (init + búsqueda)
    search_s: float         # solo búsqueda (TSC)
    init_s: float
    state_bytes: int        # memoria de las estructuras del algoritmo
    graph_bytes: int
    phase_s: dict = field(default_factory=dict)   # pared: serial / A / B (/ serial_upd)
    busy_s: dict = field(default_factory=dict)    # suma por hilo del trabajo útil: A / B
    imbalance: float = 1.0  # max/mean del trabajo útil acumulado entre hilos
    thread_expanded: list = field(default_factory=list)
    parent: np.ndarray = field(default=None, repr=False)

    @property
    def idle_frac(self) -> float:
        """Fracción del tiempo-hilo en regiones paralelas que se pierde esperando
        (barreras, fork/join, desbalance por ronda)."""
        wall = self.phase_s.get("A", 0.0) + self.phase_s.get("B", 0.0)
        if wall <= 0:
            return 0.0
        busy = self.busy_s.get("A", 0.0) + self.busy_s.get("B", 0.0)
        return max(0.0, 1.0 - busy / (self.P * wall))

    def path(self, s: int, t: int):
        if not np.isfinite(self.cost):
            return []
        out = [t]
        while out[-1] != s:
            out.append(int(self.parent[out[-1]]))
            if len(out) > self.parent.shape[0]:
                raise RuntimeError("ciclo en padre[]")
        return out[::-1]


# --------------------------------------------------------------------------- #
# A* secuencial
# --------------------------------------------------------------------------- #
class SeqWorkspace:
    def __init__(self, G: Graph):
        V = G.n_nodes
        self.g = np.empty(V, np.float64)
        self.parent = np.empty(V, np.int32)
        self.closed = np.empty(V, np.uint8)
        self.fval = np.empty(V, np.float64)
        self.pos = np.empty(V, np.int32)
        self.heap = np.empty((1, V), np.int32)
        self.hsize = np.zeros((1, 16), np.int64)
        self.stats = np.zeros(8, np.int64)
        self.tick = np.empty(1, np.int32)  # se agranda solo con trace=True
        self.tpar = np.empty(1, np.int32)  # padre de v al momento de expandirlo

    @property
    def nbytes(self) -> int:
        return sum(a.nbytes for a in vars(self).values() if isinstance(a, np.ndarray))


def solve_seq(G: Graph, s: int, t: int, ws: SeqWorkspace = None, trace: bool = False) -> Result:
    """trace=True guarda en ws.tick[v] el orden de expansión de v (-1 si no se expandió)."""
    ws = ws or SeqWorkspace(G)
    if trace:
        ws.tick = np.full(G.n_nodes, -1, np.int32)
        ws.tpar = np.full(G.n_nodes, -1, np.int32)
    t0 = time.perf_counter()
    cost = K.astar_seq_kernel(G.indptr, G.indices, G.weights, G.xs, G.ys, G.htype, s, t,
                              ws.g, ws.parent, ws.closed, ws.fval, ws.pos, ws.heap, ws.hsize,
                              ws.stats, trace, ws.tick, ws.tpar)
    wall = time.perf_counter() - t0
    hz = tsc_hz()
    st = ws.stats
    return Result("seq", 1, 1, float(cost), int(st[0]), int(st[1]), int(st[2]), int(st[0]),
                  wall, st[5] / hz, st[4] / hz, ws.nbytes, G.nbytes,
                  phase_s={"serial": st[5] / hz, "A": 0.0, "B": 0.0},
                  parent=ws.parent.copy())


# --------------------------------------------------------------------------- #
# Batch A*
# --------------------------------------------------------------------------- #
def make_owner(V: int, P: int, shift: int = 3) -> np.ndarray:
    """Dueño de cada vértice: hash multiplicativo del bloque (v >> shift).

    Bloques de 2^shift vértices consecutivos (8 = una línea de caché de g[] en
    float64) evitan false sharing al escribir g/padre/cerrado; el hash dispersa
    los bloques entre hilos para balancear la carga.
    """
    if P == 1:
        return np.zeros(V, np.int8)
    blk = np.arange(V, dtype=np.uint64) >> np.uint64(shift)
    h = (blk * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(40)
    return (h % np.uint64(P)).astype(np.int8)


class BatchWorkspace:
    """Arreglos del Batch A* para un grafo, P hilos y un tope de m nodos por hilo.

    global_open=True reserva un único heap global (variante fiel al PRAM)."""

    def __init__(self, G: Graph, P: int, m_max: int, shift: int = 3, global_open: bool = False):
        assert 1 <= P <= 127
        V = G.n_nodes
        b = max(G.max_degree, 1)
        self.P, self.m_max, self.shift, self.global_open = P, m_max, shift, global_open
        self.owner = make_owner(V, P, shift)
        cap = V if global_open else int(np.bincount(self.owner, minlength=P).max())
        self.g = np.empty(V, np.float64)
        self.parent = np.empty(V, np.int32)
        self.closed = np.empty(V, np.uint8)
        self.fval = np.empty(V, np.float64)
        self.pos = np.empty(V, np.int32)
        self.mark = np.empty(V, np.uint8)
        self.heap = np.empty((1 if global_open else P, cap), np.int32)
        self.hsize = np.zeros((self.heap.shape[0], 16), np.int64)
        self.sel = np.empty((P, m_max), np.int32)
        self.selg = np.empty((P, m_max), np.float64)
        self.fsel = np.empty((P, m_max), np.float64)
        self.nsel = np.zeros((P, 16), np.int64)
        self.lcnt = np.zeros((P, 16), np.int64)
        self.ob_v = np.empty((P, P, m_max * b), np.int32)
        self.ob_g = np.empty((P, P, m_max * b), np.float64)
        self.ob_u = np.empty((P, P, m_max * b), np.int32)
        self.ob_n = np.zeros((P, P, 16), np.int64)
        self.lbuf = np.empty((P, P * m_max * b), np.int32)
        self.tstats = np.zeros((P, K.STAT_W), np.int64)
        self.gstats = np.zeros(K.GSTAT_W, np.int64)
        self.tick = np.empty(1, np.int32)  # ronda de expansión (solo con trace=True)
        self.tthr = np.empty(1, np.int8)   # hilo que expandió el nodo
        self.tpar = np.empty(1, np.int32)  # padre de v al momento de expandirlo

    def fits(self, P, m_max, shift, global_open):
        return (self.P == P and self.m_max >= m_max and self.shift == shift
                and self.global_open == global_open)

    @property
    def nbytes(self) -> int:
        return sum(a.nbytes for a in vars(self).values() if isinstance(a, np.ndarray))


def _batch_result(name, G, ws, P, cost, wall):
    hz = tsc_hz()
    ts, gs = ws.tstats, ws.gstats
    busy = ts[:, K.S_BUSY_A] + ts[:, K.S_BUSY_B]
    rounds = int(gs[K.G_ROUNDS])
    return Result(
        name, P, gs[K.G_MSUM] / max(rounds, 1), float(cost),
        int(ts[:, K.S_EXPANDED].sum()), int(ts[:, K.S_REOPENED].sum()),
        int(ts[:, K.S_GENERATED].sum()), rounds,
        wall, gs[K.G_SEARCH] / hz, gs[K.G_INIT] / hz, ws.nbytes, G.nbytes,
        phase_s={"serial": gs[K.G_SERIAL] / hz, "A": gs[K.G_WALL_A] / hz,
                 "B": gs[K.G_WALL_B] / hz, "serial_upd": gs[K.G_SERIAL_UPD] / hz},
        busy_s={"A": ts[:, K.S_BUSY_A].sum() / hz, "B": ts[:, K.S_BUSY_B].sum() / hz},
        imbalance=float(busy.max() / busy.mean()) if busy.mean() > 0 else 1.0,
        thread_expanded=ts[:, K.S_EXPANDED].tolist(),
        parent=ws.parent.copy(),
    )


def solve_batch(G: Graph, s: int, t: int, P: int, m: int, shift: int = 3,
                adapt: bool = False, m_min: int = 16, m_max: int = None,
                signal: int = 2, tau: float = 4.0, rho_lo: float = 0.20, rho_hi: float = 0.50,
                ws: BatchWorkspace = None, trace: bool = False) -> Result:
    """Batch A* con OPEN distribuida, P hilos y m nodos por hilo y ronda (k = m·P).

    adapt=True: m es el valor inicial y se ajusta en [m_min, m_max] según la tasa de
    desperdicio por ronda (umbrales rho_lo / rho_hi). signal: 0 = reaperturas,
    1 = expansiones fuera de orden (f > f_min de la ronda siguiente + tau·w̄, con w̄ el costo
    medio de arista), 2 = ambas."""
    if m_max is None:
        m_max = max(m, 512) if adapt else m
    if adapt:
        m_min = min(m_min, m_max)
        m = min(max(m, m_min), m_max)
    if ws is None or not ws.fits(P, m_max, shift, False):
        ws = BatchWorkspace(G, P, m_max, shift)
    if trace:  # ws.tick[v] = ronda, ws.tthr[v] = hilo que expandió v (-1 si ninguno)
        ws.tick = np.full(G.n_nodes, -1, np.int32)
        ws.tthr = np.full(G.n_nodes, -1, np.int8)
        ws.tpar = np.full(G.n_nodes, -1, np.int32)
    numba.set_num_threads(P)
    t0 = time.perf_counter()
    cost = K.batch_astar_kernel(G.indptr, G.indices, G.weights, G.xs, G.ys, G.htype, s, t, P,
                                m, m_min, m_max, adapt, signal, tau * G.mean_weight, rho_lo, rho_hi,
                                ws.owner, ws.g, ws.parent, ws.closed, ws.fval, ws.pos, ws.mark,
                                ws.heap, ws.hsize, ws.sel, ws.selg, ws.fsel, ws.nsel, ws.ob_v,
                                ws.ob_g, ws.ob_u, ws.ob_n, ws.lbuf, ws.tstats, ws.gstats,
                                trace, ws.tick, ws.tthr, ws.tpar)
    wall = time.perf_counter() - t0
    return _batch_result("adaptive" if adapt else "batch", G, ws, P, cost, wall)


def solve_global(G: Graph, s: int, t: int, P: int, m: int, shift: int = 3,
                 ws: BatchWorkspace = None) -> Result:
    """Batch A* con OPEN global única (ExtraerMinK/ActualizarOPEN seriales)."""
    if ws is None or not ws.fits(P, m, shift, True):
        ws = BatchWorkspace(G, P, m, shift, global_open=True)
    numba.set_num_threads(P)
    t0 = time.perf_counter()
    cost = K.batch_global_kernel(G.indptr, G.indices, G.weights, G.xs, G.ys, G.htype, s, t, P, m,
                                 ws.owner, ws.g, ws.parent, ws.closed, ws.fval, ws.pos, ws.mark,
                                 ws.heap, ws.hsize, ws.sel, ws.selg, ws.nsel, ws.ob_v, ws.ob_g,
                                 ws.ob_u, ws.ob_n, ws.lbuf, ws.lcnt, ws.tstats, ws.gstats)
    wall = time.perf_counter() - t0
    return _batch_result("global", G, ws, P, cost, wall)
