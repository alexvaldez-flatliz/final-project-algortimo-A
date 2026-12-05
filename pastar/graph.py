"""Representación de grafos (CSR) y generación/carga de instancias.

Todo grafo se guarda en formato CSR (compressed sparse row), que es contiguo en
memoria y amigable con caché:
    vecinos de u  = indices[indptr[u] : indptr[u+1]]
    costos        = weights[indptr[u] : indptr[u+1]]

Instancias soportadas:
  * Grids 8-conexos (costo 1 ortogonal, sqrt(2) diagonal, sin "corner cutting",
    convención de los benchmarks de Moving AI Lab). Heurística octil.
  * Mapas .map de Moving AI Lab (p. ej. el set "street": ciudades reales).
  * Redes viales (OpenStreetMap) cargadas desde arrays de nodos/aristas.
    Heurística haversine (distancia geodésica, admisible y consistente).
"""
from dataclasses import dataclass, field
import math

import numpy as np
from numba import njit

H_OCTILE = 0
H_EUCLID = 1
H_HAVERSINE = 2


@dataclass
class Graph:
    indptr: np.ndarray   # int64 [V+1]
    indices: np.ndarray  # int32 [E]
    weights: np.ndarray  # float64 [E]
    xs: np.ndarray       # float64 [V]  (col | x | lon en radianes)
    ys: np.ndarray       # float64 [V]  (fila | y | lat en radianes)
    htype: int
    name: str = ""
    grid_shape: tuple = None
    cell_id: np.ndarray = field(default=None, repr=False)  # celda -> nodo (-1 bloqueada)

    @property
    def n_nodes(self) -> int:
        return self.indptr.shape[0] - 1

    @property
    def n_edges(self) -> int:
        return self.indices.shape[0]

    @property
    def max_degree(self) -> int:
        return int(np.max(np.diff(self.indptr))) if self.n_nodes else 0

    @property
    def mean_weight(self) -> float:
        return float(self.weights.mean()) if self.n_edges else 1.0

    @property
    def nbytes(self) -> int:
        return sum(a.nbytes for a in (self.indptr, self.indices, self.weights, self.xs, self.ys))

    def node_of_cell(self, row: int, col: int) -> int:
        return int(self.cell_id[row * self.grid_shape[1] + col])


# --------------------------------------------------------------------------- #
# Heurísticas (compartidas por los kernels secuencial y paralelo)
# --------------------------------------------------------------------------- #
_SQRT2_M2 = math.sqrt(2.0) - 2.0
_EARTH_R = 6371008.8 * (1.0 - 1e-9)  # leve reducción: garantiza admisibilidad ante redondeo


@njit(inline="always")
def heuristic(v, htype, xs, ys, tx, ty):
    if htype == 0:  # octil
        dx = abs(xs[v] - tx)
        dy = abs(ys[v] - ty)
        return dx + dy + _SQRT2_M2 * min(dx, dy)
    elif htype == 1:  # euclidiana
        dx = xs[v] - tx
        dy = ys[v] - ty
        return math.sqrt(dx * dx + dy * dy)
    else:  # haversine (lon/lat en radianes) -> metros
        dlat = ty - ys[v]
        dlon = tx - xs[v]
        a = math.sin(dlat * 0.5) ** 2 + math.cos(ys[v]) * math.cos(ty) * math.sin(dlon * 0.5) ** 2
        return 2.0 * _EARTH_R * math.asin(min(1.0, math.sqrt(a)))


# --------------------------------------------------------------------------- #
# Grids
# --------------------------------------------------------------------------- #
_DR = np.array([-1, 1, 0, 0, -1, -1, 1, 1], dtype=np.int64)
_DC = np.array([0, 0, -1, 1, -1, 1, -1, 1], dtype=np.int64)
_SQRT2 = math.sqrt(2.0)


@njit(cache=True)
def _move_ok(free, r, c, dr, dc):
    H, W = free.shape
    nr = r + dr
    nc = c + dc
    if nr < 0 or nr >= H or nc < 0 or nc >= W or not free[nr, nc]:
        return False
    if dr != 0 and dc != 0:  # diagonal: sin corner cutting
        return free[r + dr, c] and free[r, c + dc]
    return True


@njit(cache=True)
def _grid_to_csr(free):
    H, W = free.shape
    cid = np.full(H * W, -1, np.int32)
    n = 0
    for r in range(H):
        for c in range(W):
            if free[r, c]:
                cid[r * W + c] = n
                n += 1
    indptr = np.zeros(n + 1, np.int64)
    for r in range(H):
        for c in range(W):
            if free[r, c]:
                d = 0
                for k in range(8):
                    if _move_ok(free, r, c, _DR[k], _DC[k]):
                        d += 1
                indptr[cid[r * W + c] + 1] = d
    for i in range(n):
        indptr[i + 1] += indptr[i]
    indices = np.empty(indptr[n], np.int32)
    weights = np.empty(indptr[n], np.float64)
    xs = np.empty(n, np.float64)
    ys = np.empty(n, np.float64)
    for r in range(H):
        for c in range(W):
            if free[r, c]:
                u = cid[r * W + c]
                xs[u] = c
                ys[u] = r
                e = indptr[u]
                for k in range(8):
                    if _move_ok(free, r, c, _DR[k], _DC[k]):
                        indices[e] = cid[(r + _DR[k]) * W + (c + _DC[k])]
                        weights[e] = _SQRT2 if k >= 4 else 1.0
                        e += 1
    return cid, indptr, indices, weights, xs, ys


def grid_graph(free: np.ndarray, name: str = "grid") -> Graph:
    free = np.ascontiguousarray(free, dtype=np.bool_)
    cid, indptr, indices, weights, xs, ys = _grid_to_csr(free)
    return Graph(indptr, indices, weights, xs, ys, H_OCTILE, name, free.shape, cid)


def random_grid(H: int, W: int, density: float, seed: int) -> np.ndarray:
    """Obstáculos uniformes con densidad `density`."""
    rng = np.random.default_rng(seed)
    return rng.random((H, W)) >= density


def rooms_grid(H: int, W: int, room: int, density: float, seed: int, door: int = 3) -> np.ndarray:
    """Habitaciones de lado `room` separadas por muros con una puerta por muro.

    La heurística octil es engañosa en estos mapas (la línea recta choca con
    muros), por lo que A* expande muchos más nodos que el largo del camino:
    son las instancias donde más paralelismo hay (ver análisis N/L).
    """
    rng = np.random.default_rng(seed)
    free = rng.random((H, W)) >= density
    for r in range(0, H, room):
        free[r, :] = False
    for c in range(0, W, room):
        free[:, c] = False
    # una puerta por cada segmento de muro -> todas las habitaciones conectadas
    for r in range(0, H, room):
        for c0 in range(0, W, room):
            c1 = min(c0 + room, W)
            if c1 - c0 > door + 1 and r > 0:
                p = rng.integers(c0 + 1, c1 - door)
                free[r, p:p + door] = True
    for c in range(0, W, room):
        for r0 in range(0, H, room):
            r1 = min(r0 + room, H)
            if r1 - r0 > door + 1 and c > 0:
                p = rng.integers(r0 + 1, r1 - door)
                free[p:p + door, c] = True
    return free


def load_movingai_map(path: str) -> np.ndarray:
    """Lee un .map de Moving AI Lab. Transitables: '.', 'G', 'S'."""
    with open(path, "r") as fh:
        lines = fh.read().splitlines()
    i = 0
    H = W = None
    while lines[i].strip() != "map":
        key, *val = lines[i].split()
        if key == "height":
            H = int(val[0])
        elif key == "width":
            W = int(val[0])
        i += 1
    rows = lines[i + 1:i + 1 + H]
    arr = np.array([list(row[:W]) for row in rows])
    return np.isin(arr, [".", "G", "S"])


def load_movingai_scen(path: str):
    """Devuelve lista de (sx, sy, gx, gy, costo_optimo) de un .scen."""
    out = []
    with open(path, "r") as fh:
        for line in fh.read().splitlines()[1:]:
            parts = line.split("\t") if "\t" in line else line.split()
            if len(parts) < 9:
                continue
            sx, sy, gx, gy = (int(p) for p in parts[4:8])
            out.append((sx, sy, gx, gy, float(parts[8])))
    return out


# --------------------------------------------------------------------------- #
# Selección de extremos (s, t) alejados y conectados
# --------------------------------------------------------------------------- #
@njit(cache=True)
def reachable_from(indptr, indices, s):
    V = indptr.shape[0] - 1
    seen = np.zeros(V, np.bool_)
    stack = np.empty(V, np.int32)
    top = 0
    stack[top] = s
    top += 1
    seen[s] = True
    while top > 0:
        top -= 1
        u = stack[top]
        for e in range(indptr[u], indptr[u + 1]):
            v = indices[e]
            if not seen[v]:
                seen[v] = True
                stack[top] = v
                top += 1
    return seen


def far_endpoints(G: Graph, min_frac: float = 0.25):
    """s = nodo más cercano a la esquina superior-izquierda que pertenece a una componente
    grande (>= min_frac de V); t = el alcanzable más lejano hacia la esquina opuesta.
    Maximiza la longitud de la búsqueda y evita s aislados por obstáculos."""
    key = G.xs + G.ys
    order = np.argsort(key, kind="stable")
    seen = None
    for s in order[:2000]:
        seen = reachable_from(G.indptr, G.indices, int(s))
        if seen.sum() >= min_frac * G.n_nodes:
            break
    s = int(s)
    t = int(np.argmax(np.where(seen, key, -np.inf)))
    return s, t


# --------------------------------------------------------------------------- #
# Redes viales
# --------------------------------------------------------------------------- #
def road_graph(lon_deg, lat_deg, src, dst, length_m, name="road") -> Graph:
    """Construye un grafo dirigido CSR desde listas de aristas (u -> v, metros)."""
    src = np.asarray(src, np.int64)
    dst = np.asarray(dst, np.int64)
    length_m = np.asarray(length_m, np.float64)
    V = len(lon_deg)
    order = np.argsort(src, kind="stable")
    src, dst, length_m = src[order], dst[order], length_m[order]
    indptr = np.zeros(V + 1, np.int64)
    np.add.at(indptr, src + 1, 1)
    indptr = np.cumsum(indptr)
    xs = np.radians(np.asarray(lon_deg, np.float64))
    ys = np.radians(np.asarray(lat_deg, np.float64))
    return Graph(indptr, dst.astype(np.int32), length_m, xs, ys, H_HAVERSINE, name)
