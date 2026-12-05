"""Animaciones didácticas en cámara lenta sobre un grid pequeño (cada vértice visible).

  anim_detalle_batch.gif        Batch A*, ronda por ronda, en 3 cuadros por ronda:
                                Fase 1: selección del lote (los m mejores de cada hilo),
                                Fase 2: expansión (flechas u -> v, color del hilo),
                                Fases 3-4: reducción por destino y actualización de OPEN.
  anim_detalle_comparacion.gif  A* secuencial (1 nodo por iteración) vs Batch A*
                                (k nodos por ronda), lado a lado.

Las animaciones usan un simulador paso a paso en Python con la MISMA lógica del
kernel Numba (dueño = hash por bloques, P heaps, podas g' >= g[v] y g'+h >= g[t],
desempate por mayor g, parada g[t] <= f_min). Al final se verifica que el costo
coincide con el del kernel real.

Uso:  python scripts/visualize_detail.py [--P 4] [--m 2] [--fps 1.5]
"""
import argparse
import heapq
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pastar import grid_graph, solve_seq, solve_batch  # noqa: E402
from pastar.solver import make_owner  # noqa: E402

RES = os.path.join(os.path.dirname(__file__), "..", "results")
TC = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
INK, INK2, OBST, PATH, EDGE = "#191919", "#666666", "#bdbdbd", "#ec4647", "#9c9c9c"
UNSEEN, OPEN, CLOSED = 0, 1, 2


def tint(color, a=0.45):
    r, g, b = to_rgb(color)
    return (1 - a * (1 - r), 1 - a * (1 - g), 1 - a * (1 - b))


# --------------------------------------------------------------------------- #
# Mapa didáctico: dos muros con paso estrecho -> la heurística engaña y A* explora
# --------------------------------------------------------------------------- #
def demo_map(seed=3):
    H, W = 16, 28
    rng = np.random.default_rng(seed)
    free = rng.random((H, W)) >= 0.10
    free[2:, 13] = False      # muro 1: paso arriba
    free[:11, 19] = False     # muro 2: paso abajo
    s_rc, t_rc = (8, 2), (7, 25)
    for r, c in (s_rc, t_rc):
        free[max(r - 1, 0):r + 2, max(c - 1, 0):c + 2] = True
    free[0:2, 12:15] = True
    free[11:16, 18:21] = True
    return free, s_rc, t_rc


# --------------------------------------------------------------------------- #
# Simuladores paso a paso (misma lógica que los kernels)
# --------------------------------------------------------------------------- #
class Sim:
    def __init__(self, G, s, t):
        self.G, self.s, self.t = G, s, t
        dx = np.abs(G.xs - G.xs[t])
        dy = np.abs(G.ys - G.ys[t])
        self.h = dx + dy + (math.sqrt(2) - 2) * np.minimum(dx, dy)
        V = G.n_nodes
        self.g = np.full(V, np.inf)
        self.par = np.full(V, -1)
        self.st = np.zeros(V, np.int8)
        self.who = np.full(V, -1)   # hilo que lo expandió por última vez
        self.g[s] = 0.0

    def snap(self):
        return dict(g=self.g.copy(), par=self.par.copy(), st=self.st.copy(), who=self.who.copy())

    def neighbors(self, u):
        G = self.G
        for e in range(G.indptr[u], G.indptr[u + 1]):
            yield int(G.indices[e]), float(G.weights[e])

    @staticmethod
    def clean(q, st, g):
        while q and (st[q[0][2]] != OPEN or -q[0][1] != g[q[0][2]]):
            heapq.heappop(q)

    def path(self):
        if not np.isfinite(self.g[self.t]):
            return []
        p = [self.t]
        while p[-1] != self.s:
            p.append(int(self.par[p[-1]]))
        return p[::-1]


def sim_seq(G, s, t):
    S = Sim(G, s, t)
    q = [(S.h[s], -0.0, s)]
    S.st[s] = OPEN
    steps = []
    while q:
        Sim.clean(q, S.st, S.g)
        if not q:
            break
        f, _, u = heapq.heappop(q)
        if u == t:
            break
        S.st[u] = CLOSED
        S.who[u] = 0
        edges = []
        for v, w in S.neighbors(u):
            nv = S.g[u] + w
            if nv < S.g[v]:
                S.g[v], S.par[v] = nv, u
                S.st[v] = OPEN
                heapq.heappush(q, (nv + S.h[v], -nv, v))
                edges.append((u, v))
        steps.append(dict(u=u, f=f, edges=edges, after=S.snap()))
    return S, steps


def sim_batch(G, s, t, P, m):
    S = Sim(G, s, t)
    owner = make_owner(G.n_nodes, P)
    heaps = [[] for _ in range(P)]
    heapq.heappush(heaps[owner[s]], (S.h[s], -0.0, s))
    S.st[s] = OPEN
    rounds = []
    while True:
        fmin = math.inf
        for q in heaps:
            Sim.clean(q, S.st, S.g)
            if q:
                fmin = min(fmin, q[0][0])
        gt = S.g[t]
        if gt <= fmin:
            break
        before = S.snap()
        # Fase 1: cada hilo extrae hasta m nodos de SU heap
        sel = []
        for th in range(P):
            c = 0
            while c < m:
                Sim.clean(heaps[th], S.st, S.g)
                if not heaps[th] or heaps[th][0][0] >= gt:
                    break
                f, _, u = heapq.heappop(heaps[th])
                S.st[u] = CLOSED
                S.who[u] = th
                sel.append((th, u, S.g[u], f))
                c += 1
        # Fase 2: expansión -> candidatos (hilo, u, v, g')
        cands = []
        for th, u, gu, _ in sel:
            for v, w in S.neighbors(u):
                nv = gu + w
                if nv >= S.g[v] or nv + S.h[v] >= gt:
                    continue
                cands.append((th, u, v, nv))
        # Fase 3: reducción por destino (el dueño de v se queda con el mínimo)
        changed = []
        for th, u, v, nv in cands:
            if nv < S.g[v]:
                S.g[v], S.par[v] = nv, u
                if v not in changed:
                    changed.append(v)
        # Fase 4: actualizar OPEN (reabrir si estaba cerrado)
        new = reop = 0
        for v in changed:
            if S.st[v] == CLOSED:
                reop += 1
            elif S.st[v] == UNSEEN:
                new += 1
            S.st[v] = OPEN
            heapq.heappush(heaps[owner[v]], (S.g[v] + S.h[v], -S.g[v], v))
        rounds.append(dict(before=before, sel=sel, cands=cands, changed=changed, new=new, reop=reop,
                           fmin=fmin, gt=gt, after=S.snap()))
    return S, rounds, owner


# --------------------------------------------------------------------------- #
# Dibujo
# --------------------------------------------------------------------------- #
class Drawer:
    def __init__(self, G, free, s, t):
        self.G, self.free, self.s, self.t = G, free, s, t
        self.x, self.y = G.xs, G.ys
        H, W = free.shape
        img = np.ones((H, W, 3))
        img[~free] = to_rgb(OBST)
        self.img = img
        # aristas del grafo (una vez por par) para el fondo
        segs = []
        for u in range(G.n_nodes):
            for e in range(G.indptr[u], G.indptr[u + 1]):
                v = G.indices[e]
                if u < v:
                    segs.append([(self.x[u], self.y[u]), (self.x[v], self.y[v])])
        self.graph_segs = segs

    def base(self, ax, title):
        ax.clear()
        ax.imshow(self.img, interpolation="nearest", zorder=0)
        ax.add_collection(LineCollection(self.graph_segs, colors="#ececec", linewidths=0.6, zorder=1))
        ax.set_xlim(-0.6, self.free.shape[1] - 0.4)
        ax.set_ylim(self.free.shape[0] - 0.4, -0.6)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect("equal")
        for sp in ax.spines.values():
            sp.set_color("#c2c2c2")
        ax.set_title(title, fontsize=11, fontweight="bold", color=INK, loc="left")

    def state(self, ax, snap, closed_color, path=None, highlight=None, arrows=None, fresh=None):
        x, y, st, par = self.x, self.y, snap["st"], snap["par"]
        # árbol de padres (cómo se llegó a cada vértice)
        tree = [[(x[par[v]], y[par[v]]), (x[v], y[v])] for v in np.nonzero(par >= 0)[0]]
        ax.add_collection(LineCollection(tree, colors=EDGE, linewidths=1.1, zorder=2))
        un = st == UNSEEN
        ax.scatter(x[un], y[un], s=7, c="#cfcfcf", zorder=3, linewidths=0)
        cl = np.nonzero(st == CLOSED)[0]
        ax.scatter(x[cl], y[cl], s=46, c=[closed_color(v, snap) for v in cl], edgecolors="white",
                   linewidths=0.6, zorder=4)
        op = np.nonzero(st == OPEN)[0]
        ax.scatter(x[op], y[op], s=46, c="white", edgecolors=INK, linewidths=1.2, zorder=4)
        if fresh is not None and len(fresh):
            fr = np.array(fresh)
            ax.scatter(x[fr], y[fr], s=110, facecolors="none", edgecolors=INK, linewidths=1.8, zorder=6)
        if arrows:
            for (u, v, col) in arrows:
                ax.annotate("", xy=(x[v], y[v]), xytext=(x[u], y[u]), zorder=7,
                            arrowprops=dict(arrowstyle="-|>", color=col, lw=1.8, mutation_scale=9,
                                            shrinkA=4, shrinkB=4))
        if highlight:
            hx = [x[u] for u, _ in highlight]
            hy = [y[u] for u, _ in highlight]
            ax.scatter(hx, hy, s=170, c=[c for _, c in highlight], edgecolors=INK, linewidths=1.6, zorder=8)
        if path:
            ax.plot(x[path], y[path], color=PATH, lw=3.2, zorder=9, solid_capstyle="round")
        ax.plot(x[self.s], y[self.s], "o", ms=13, mfc="white", mec=INK, mew=2.4, zorder=10)
        ax.plot(x[self.t], y[self.t], "*", ms=19, mfc=INK, mec="white", mew=1, zorder=10)


def rc(G, v):
    return int(G.ys[v]), int(G.xs[v])


def legend_handles(P):
    h = [Line2D([], [], marker="o", ls="none", ms=11, mfc=TC[i], mec=INK, label=f"hilo {i}") for i in range(P)]
    h += [Line2D([], [], marker="o", ls="none", ms=7, mfc="white", mec=INK, label="en OPEN (frontera)"),
          Line2D([], [], marker="o", ls="none", ms=7, mfc=tint(TC[0]), mec="white", label="cerrado (tinte del hilo)"),
          Line2D([], [], color=EDGE, lw=1.2, label="padre[v] → v"),
          Line2D([], [], color=PATH, lw=3, label="ruta óptima"),
          Line2D([], [], marker="o", ls="none", ms=9, mfc="white", mec=INK, mew=2, label="inicio"),
          Line2D([], [], marker="*", ls="none", ms=12, mfc=INK, mec="white", label="destino")]
    return h


# --------------------------------------------------------------------------- #
def make_batch_gif(G, free, s, t, P, m, Sb, rounds, fps):
    D = Drawer(G, free, s, t)
    who_col = lambda v, snap: tint(TC[snap["who"][v] % len(TC)])  # noqa: E731
    path = Sb.path()
    R = len(rounds)
    frames = [(r, ph) for r in range(R) for ph in (1, 2, 3)] + [(R, 4)] * int(fps * 6)
    fig = plt.figure(figsize=(14.5, 7.2))
    ax = fig.add_axes([0.01, 0.10, 0.62, 0.80])
    ax_t = fig.add_axes([0.645, 0.10, 0.35, 0.80])
    fig.legend(handles=legend_handles(P), loc="lower center", ncol=P + 6, frameon=False, fontsize=8.5)
    fig.suptitle(f"Batch A* paso a paso — {P} hilos, m = {m} nodos por hilo, lote k = m·P = {m*P}",
                 fontsize=13, fontweight="bold", color=INK, x=0.01, ha="left")
    tot = {"exp": 0, "reop": 0}
    cum = []
    for rd in rounds:
        tot["exp"] += len(rd["sel"])
        tot["reop"] += rd["reop"]
        cum.append(dict(tot))

    def fmt_f(x):
        return "∞" if not np.isfinite(x) else f"{x:.2f}"

    def update(i):
        r, ph = frames[i]
        ax_t.clear()
        ax_t.axis("off")
        if ph == 4:
            D.base(ax, f"Fin: g[t] = {Sb.g[t]:.2f} ≤ f_min  →  ruta óptima")
            D.state(ax, rounds[-1]["after"], who_col, path=path)
            lines = [("Búsqueda terminada", True), ("", False),
                     (f"rondas (iteraciones paralelas): {R}", False),
                     (f"nodos expandidos: {cum[-1]['exp']}", False),
                     (f"reaperturas: {cum[-1]['reop']}", False),
                     (f"costo de la ruta: {Sb.g[t]:.2f}", False), ("", False),
                     ("Condición de parada (línea 6 PRAM):", True),
                     ("  g[t] ≤ mín f(OPEN)  →  ningún nodo", False),
                     ("  abierto puede mejorar la ruta.", False)]
        else:
            rd = rounds[r]
            ttl = {1: "Fase 1 — Selección del lote", 2: "Fase 2 — Expansión concurrente",
                   3: "Fases 3-4 — Reducción por destino y OPEN"}[ph]
            D.base(ax, f"Ronda {r + 1}/{R}  ·  {ttl}")
            hl = [(u, TC[th]) for th, u, _, _ in rd["sel"]]
            if ph == 1:
                D.state(ax, rd["before"], who_col, highlight=hl)
            elif ph == 2:
                arrows = [(u, v, TC[th]) for th, u, v, _ in rd["cands"]]
                D.state(ax, rd["before"], who_col, highlight=hl, arrows=arrows)
            else:
                D.state(ax, rd["after"], who_col, fresh=rd["changed"])
            lines = [(f"Ronda {r + 1} de {R}", True),
                     (f"f_min = {fmt_f(rd['fmin'])}    g[t] = {fmt_f(rd['gt'])}", False), ("", False),
                     ("Fase 1: cada hilo extrae sus m mejores", ph == 1),
                     ("         de SU heap (OPEN distribuida)", ph == 1),
                     ("         nodo = (fila, col)", False)]
            for th, u, gu, f in rd["sel"]:
                rr, cc = rc(G, u)
                lines.append((f"   hilo {th}: nodo ({rr:2d},{cc:2d})  f={f:6.2f}  g={gu:6.2f}", ph == 1))
            n2 = str(len(rd["cands"])) if ph >= 2 else "…"
            n3 = str(len(rd["changed"])) if ph >= 3 else "…"
            n4 = f"{rd['new']} nuevos en OPEN, {rd['reop']} reabiertos" if ph >= 3 else "…"
            lines += [("", False),
                      (f"Fase 2: {n2} candidatos u→v generados", ph == 2),
                      ("         (flecha = color del hilo que expande)", ph == 2), ("", False),
                      (f"Fase 3: {n3} vértices mejoran g[v]", ph == 3),
                      ("         (el dueño de v se queda con el mínimo)", ph == 3),
                      (f"Fase 4: {n4}", ph == 3),
                      ("         (círculo grueso = cambió en esta ronda)", ph == 3), ("", False),
                      (f"Acumulado: {cum[r]['exp']} expandidos, {cum[r]['reop']} reaperturas", False)]
        yy = 0.98
        for text, bold in lines:
            ax_t.text(0.0, yy, text, transform=ax_t.transAxes, fontsize=9.6, va="top",
                      family="Consolas", color=INK if bold or not text.startswith(" ") else INK2,
                      fontweight="bold" if bold else "normal")
            yy -= 0.043
        return []

    anim = FuncAnimation(fig, update, frames=len(frames), blit=False)
    out = os.path.join(RES, "anim_detalle_batch.gif")
    anim.save(out, writer=PillowWriter(fps=fps), dpi=80)
    # cuadros fijos para el informe: fases de la ronda intermedia
    mid = R // 2
    for ph in (1, 2, 3):
        update(frames.index((mid, ph)))
        fig.savefig(os.path.join(RES, f"fig_detalle_fase{ph}.png"), dpi=130)
    plt.close(fig)
    return out


def make_compare_gif(G, free, s, t, P, m, Ss, steps, Sb, rounds, fps):
    D = Drawer(G, free, s, t)
    seq_col = lambda v, snap: tint(TC[0])  # noqa: E731
    who_col = lambda v, snap: tint(TC[snap["who"][v] % len(TC)])  # noqa: E731
    N, R = len(steps), len(rounds)
    n_frames = N + int(fps * 4)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14.5, 5.6))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.80, bottom=0.12, wspace=0.03)
    fig.legend(handles=legend_handles(P), loc="lower center", ncol=P + 6, frameon=False, fontsize=8.5)
    fig.suptitle("Misma búsqueda, contada en iteraciones: A* secuencial expande 1 nodo por iteración; "
                 f"Batch A* expande hasta k = {m*P} por ronda", fontsize=12, fontweight="bold", color=INK)
    fig.text(0.5, 0.855, "Una ronda paralela cuesta más que una iteración secuencial (barreras, buzones), "
             "por eso el speedup real medido es ~2-3×, no k×.", ha="center", fontsize=9, color=INK2)

    def update(i):
        k = min(i, N - 1)
        st = steps[k]
        done_s = i >= N - 1
        D.base(a1, f"A* secuencial — iteración {k + 1}/{N}" + ("  ✓" if done_s else ""))
        D.state(a1, st["after"], seq_col, path=Ss.path() if done_s else None,
                highlight=None if done_s else [(st["u"], TC[0])],
                arrows=None if done_s else [(u, v, TC[0]) for u, v in st["edges"]])
        r = min(i, R - 1)
        rd = rounds[r]
        done_b = i >= R - 1
        D.base(a2, f"Batch A* ({P} hilos) — ronda {r + 1}/{R}" + ("  ✓ terminó" if done_b else ""))
        D.state(a2, rd["after"], who_col, path=Sb.path() if done_b else None,
                highlight=None if done_b else [(u, TC[th]) for th, u, _, _ in rd["sel"]])
        return []

    anim = FuncAnimation(fig, update, frames=n_frames, blit=False)
    out = os.path.join(RES, "anim_detalle_comparacion.gif")
    anim.save(out, writer=PillowWriter(fps=fps), dpi=80)
    update(R - 1)  # instante en que Batch A* termina
    fig.savefig(os.path.join(RES, "fig_detalle_comparacion.png"), dpi=130)
    plt.close(fig)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--P", type=int, default=4)
    ap.add_argument("--m", type=int, default=2)
    ap.add_argument("--fps", type=float, default=1.5, help="cuadros por segundo del GIF de detalle")
    ap.add_argument("--fps-compare", type=float, default=5)
    a = ap.parse_args()
    free, (sr, sc), (tr, tc) = demo_map()
    G = grid_graph(free, "demo")
    s, t = G.node_of_cell(sr, sc), G.node_of_cell(tr, tc)
    Ss, steps = sim_seq(G, s, t)
    Sb, rounds, _ = sim_batch(G, s, t, a.P, a.m)
    # verificación contra los kernels reales
    ks, kb = solve_seq(G, s, t), solve_batch(G, s, t, a.P, a.m)
    assert abs(Ss.g[t] - ks.cost) < 1e-9 and abs(Sb.g[t] - kb.cost) < 1e-9, "simulador != kernel"
    print(f"grid {free.shape}, V={G.n_nodes}: costo={ks.cost:.3f} | seq: {len(steps)} iteraciones "
          f"(kernel {ks.expanded}) | batch P={a.P} m={a.m}: {len(rounds)} rondas "
          f"(kernel {kb.rounds}), {sum(len(r['sel']) for r in rounds)} expandidos (kernel {kb.expanded})")
    os.makedirs(RES, exist_ok=True)
    print("guardado:", make_batch_gif(G, free, s, t, a.P, a.m, Sb, rounds, a.fps))
    print("guardado:", make_compare_gif(G, free, s, t, a.P, a.m, Ss, steps, Sb, rounds, a.fps_compare))


if __name__ == "__main__":
    main()
