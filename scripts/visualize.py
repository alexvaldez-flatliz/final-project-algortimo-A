"""Animación: A* secuencial (1 hilo) vs Batch A* (P hilos) buscando la ruta en un mapa.

Ambos paneles avanzan sincronizados con el TIEMPO REAL medido (mediana de 5
ejecuciones). El nodo expandido en la posición i de A* secuencial aparece en
t = (i/N)·T_seq; los de la ronda r de Batch A* aparecen en t = (r/R)·T_batch.
  - celeste: zona ya explorada
  - color fuerte: expansiones recientes (en Batch A*, un color por hilo)
  - rojo: ruta óptima, que aparece cuando cada algoritmo termina

Uso:  python scripts/visualize.py [--instance street-12] [--P 6] [--m 32]
Salida: results/anim_ruta.gif y results/fig_ruta.png
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pastar import solve_seq, solve_batch, BatchWorkspace, SeqWorkspace  # noqa: E402
from pastar.instances import build  # noqa: E402

RES = os.path.join(os.path.dirname(__file__), "..", "results")
THREAD_C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17",
            "#6a4ce2", "#9c9c9c"]
OBST, FREE, OLD, PATH, INK, INK2 = "#d4d4d4", "#ffffff", "#cce3fd", "#ec4647", "#191919", "#666666"


def median_time(fn, reps=5):
    fn()
    ts = sorted(fn().time_s for _ in range(reps))
    return ts[len(ts) // 2]


class Panel:
    """Estado de un panel: tiempo de expansión y color 'reciente' de cada celda."""

    def __init__(self, ax, G, t_cell, recent_rgb, t_end, n_expanded, path_rc, title):
        H, W = G.grid_shape
        self.ax, self.t_cell, self.recent, self.t_end, self.path_rc = ax, t_cell, recent_rgb, t_end, path_rc
        self.base = np.empty((H, W, 3))
        self.base[:] = to_rgb(OBST)
        free = (G.cell_id >= 0).reshape(H, W)
        self.base[free] = to_rgb(FREE)
        self.order = np.sort(t_cell[np.isfinite(t_cell)])
        self.n_exp = n_expanded
        self.im = ax.imshow(self.base, interpolation="antialiased")
        (self.line,) = ax.plot([], [], color=PATH, lw=2.4, solid_capstyle="round", zorder=4)
        self.txt = ax.text(0.02, 0.02, "", transform=ax.transAxes, fontsize=9, color=INK, va="bottom",
                           bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#c2c2c2", lw=0.8))
        ax.set_title(title, fontsize=11, fontweight="bold", color=INK)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color("#c2c2c2")

    def draw(self, tau, window):
        img = self.base.copy()
        done = self.t_cell <= tau
        img[done] = to_rgb(OLD)
        rec = done & (self.t_cell > tau - window)
        img[rec] = self.recent[rec]
        self.im.set_data(img)
        n = int(np.searchsorted(self.order, tau, side="right") / max(len(self.order), 1) * self.n_exp)
        if tau >= self.t_end:
            r, c = self.path_rc
            self.line.set_data(c, r)
            self.txt.set_text(f"Ruta encontrada en {self.t_end*1e3:.1f} ms\n"
                              f"nodos expandidos: {self.n_exp:,}")
        else:
            self.line.set_data([], [])
            self.txt.set_text(f"t = {tau*1e3:6.1f} ms   buscando...\nnodos expandidos: {n:,}")
        return self.im, self.line, self.txt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instance", default="street-12")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--P", type=int, default=6)
    ap.add_argument("--m", type=int, default=32)
    ap.add_argument("--frames", type=int, default=90)
    ap.add_argument("--fps", type=int, default=15)
    a = ap.parse_args()

    G, s, t, label = build(a.instance, a.seed)
    if G.grid_shape is None:
        sys.exit("La animación requiere una instancia de grid (random-*, rooms-*, street-*).")
    H, W = G.grid_shape
    P, m = a.P, a.m

    # 1) tiempos reales (sin instrumentación)
    wseq, wb = SeqWorkspace(G), BatchWorkspace(G, P, m)
    T_seq = median_time(lambda: solve_seq(G, s, t, ws=wseq))
    T_b = median_time(lambda: solve_batch(G, s, t, P, m, ws=wb))
    # 2) ejecuciones con traza (orden de expansión)
    rs = solve_seq(G, s, t, ws=wseq, trace=True)
    rb = solve_batch(G, s, t, P, m, ws=wb, trace=True)
    assert abs(rs.cost - rb.cost) < 1e-6 * rs.cost
    print(f"{G.name}: T_seq={T_seq*1e3:.1f} ms  T_batch={T_b*1e3:.1f} ms  "
          f"speedup={T_seq/T_b:.2f}x  costo={rs.cost:.2f}  rondas={rb.rounds}")

    rows, cols = G.ys.astype(np.int64), G.xs.astype(np.int64)
    flat = rows * W + cols

    def to_grid(vals):
        out = np.full(H * W, np.inf)
        out[flat] = vals
        return out.reshape(H, W)

    t_seq = to_grid(np.where(wseq.tick >= 0, (wseq.tick + 1) / max(rs.expanded, 1) * T_seq, np.inf))
    t_bat = to_grid(np.where(wb.tick >= 0, wb.tick / max(rb.rounds, 1) * T_b, np.inf))
    rec_seq = np.empty((H, W, 3))
    rec_seq[:] = to_rgb(THREAD_C[0])
    thr = np.zeros(H * W, np.int64)
    thr[flat] = np.maximum(wb.tthr, 0)
    rec_bat = np.array([to_rgb(c) for c in THREAD_C])[thr % len(THREAD_C)].reshape(H, W, 3)

    def path_rc(r):
        p = np.array(r.path(s, t))
        return rows[p], cols[p]

    def make_fig():
        fig, axes = plt.subplots(1, 2, figsize=(11.6, 6.4))
        fig.patch.set_facecolor("white")
        ps = Panel(axes[0], G, t_seq, rec_seq, T_seq, rs.expanded, path_rc(rs), "A* secuencial — 1 hilo")
        pb = Panel(axes[1], G, t_bat, rec_bat, T_b, rb.expanded, path_rc(rb),
                   f"Batch A* — {P} hilos (lote k = {m}·{P} = {m*P})")
        for ax in axes:
            ax.plot(cols[s], rows[s], "o", ms=9, mfc="white", mec=INK, mew=2, zorder=5)
            ax.plot(cols[t], rows[t], "*", ms=15, mfc=INK, mec="white", mew=1, zorder=5)
        handles = [Patch(color=THREAD_C[i], label=f"hilo {i}") for i in range(min(P, len(THREAD_C)))]
        handles += [Patch(color=OLD, label="explorado"), Patch(color=PATH, label="ruta óptima")]
        fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=9)
        fig.suptitle(f"{G.name} (Moving AI)  ·  costo óptimo {rs.cost:.1f}  ·  "
                     f"Batch A* {T_seq/T_b:.2f}× más rápido", fontsize=12, fontweight="bold", color=INK)
        fig.text(0.5, 0.905, "○ inicio   ★ destino   ·   ambos paneles avanzan según el tiempo real medido "
                 "(mediana de 5 ejecuciones)", ha="center", fontsize=9, color=INK2)
        fig.subplots_adjust(left=0.02, right=0.98, top=0.86, bottom=0.08, wspace=0.04)
        return fig, ps, pb

    window = 0.06 * T_seq
    os.makedirs(RES, exist_ok=True)

    # Figura estática: instante en que termina Batch A* y en que termina A* secuencial
    for tau, suffix in [(T_b, "a"), (T_seq, "b")]:
        fig, ps, pb = make_fig()
        ps.draw(tau, window)
        pb.draw(tau, window)
        fig.savefig(os.path.join(RES, f"fig_ruta_{suffix}.png"), dpi=140)
        plt.close(fig)

    # Animación
    fig, ps, pb = make_fig()
    hold = a.fps * 2
    taus = list(np.linspace(0, T_seq, a.frames)) + [T_seq] * hold

    def update(i):
        return (*ps.draw(taus[i], window), *pb.draw(taus[i], window))

    anim = FuncAnimation(fig, update, frames=len(taus), blit=False)
    out = os.path.join(RES, "anim_ruta.gif")
    anim.save(out, writer=PillowWriter(fps=a.fps), dpi=90)
    plt.close(fig)
    print("guardado:", os.path.abspath(out), "y fig_ruta_a.png / fig_ruta_b.png")


if __name__ == "__main__":
    main()
