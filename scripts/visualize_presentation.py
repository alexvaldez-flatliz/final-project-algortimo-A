"""Animación para la presentación: mapa real de Milán + lupa con detalle de nodos.

Cada fila es un algoritmo (arriba A* secuencial, abajo Batch A* con P hilos):
  - izquierda: el mapa completo (1024×1024) con la zona explorada y la ruta.
  - derecha: una LUPA sobre un tramo de la ruta óptima, donde se ven los vértices,
    el árbol de búsqueda (padre -> hijo, tal como estaba al expandir cada nodo),
    la frontera OPEN, los nodos que se expanden en ese instante (color del hilo) y
    las flechas u -> v de los candidatos que generan.

Ambas filas avanzan sincronizadas con el TIEMPO REAL medido (mediana de 5
ejecuciones). Cuando la frontera pasa por la lupa, el video entra en cámara lenta
(lo indica el contador superior derecho).

Uso:   python scripts/visualize_presentation.py [--instance street-12] [--P 6] [--m 32]
Salida: results/presentacion_ruta.mp4 (1920×1080), results/presentacion_ruta.gif (960×540),
        results/fig_presentacion.png
"""
import argparse
import os
import subprocess
import sys

import imageio_ffmpeg
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.animation import FFMpegWriter, FuncAnimation  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pastar import solve_seq, solve_batch, BatchWorkspace, SeqWorkspace  # noqa: E402
from pastar.instances import build  # noqa: E402

RES = os.path.join(os.path.dirname(__file__), "..", "results")
TC = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
INK, INK2, OBST, OLD, PATH, EDGE = "#191919", "#666666", "#d4d4d4", "#cce3fd", "#ec4647", "#8f8f8f"
FPS = 10


def tint(color, a=0.45):
    r, g, b = to_rgb(color)
    return (1 - a * (1 - r), 1 - a * (1 - g), 1 - a * (1 - b))


def median_time(fn, reps=5):
    fn()
    ts = sorted(fn().time_s for _ in range(reps))
    return ts[len(ts) // 2]


def reach_times(G, te, s):
    """Instante en que v entra a OPEN: la primera expansión de un vecino suyo."""
    src = np.repeat(np.arange(G.n_nodes, dtype=np.int64), np.diff(G.indptr))
    r = np.full(G.n_nodes, np.inf)
    np.minimum.at(r, G.indices, te[src])
    r[s] = 0.0
    return r


class Run:
    """Traza de un algoritmo mapeada al tiempo real."""

    def __init__(self, G, s, t, name, te, thr, tpar, T, n_exp, path, colors):
        self.name, self.te, self.thr, self.tpar, self.T = name, te, thr, tpar, T
        self.n_exp, self.path, self.colors = n_exp, np.array(path), colors
        self.reach = reach_times(G, te, s)
        fin = np.sort(te[np.isfinite(te)])
        self.sorted_te, self.scale = fin, n_exp / max(len(fin), 1)
        H, W = G.grid_shape
        flat = G.ys.astype(np.int64) * W + G.xs.astype(np.int64)
        self.te_grid = np.full(H * W, np.inf)
        self.te_grid[flat] = te
        self.te_grid = self.te_grid.reshape(H, W)
        th = np.zeros(H * W, np.int64)
        th[flat] = np.maximum(thr, 0)
        self.rec_rgb = np.array([to_rgb(c) for c in colors])[th % len(colors)].reshape(H, W, 3)

    def expanded_at(self, tau):
        return int(np.searchsorted(self.sorted_te, tau, side="right") * self.scale)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instance", default="street-12")
    ap.add_argument("--P", type=int, default=6)
    ap.add_argument("--m", type=int, default=32)
    ap.add_argument("--base-frames", type=int, default=200, help="cuadros a velocidad normal")
    ap.add_argument("--slow", type=float, default=5.0, help="factor de cámara lenta en la lupa")
    ap.add_argument("--still", action="store_true", help="solo genera las imágenes fijas")
    a = ap.parse_args()

    G, s, t, label = build(a.instance, 0)
    H, W = G.grid_shape
    P, m = a.P, a.m
    x, y = G.xs, G.ys

    # ---- tiempos reales y trazas -------------------------------------------
    wseq, wb = SeqWorkspace(G), BatchWorkspace(G, P, m)
    T_seq = median_time(lambda: solve_seq(G, s, t, ws=wseq))
    T_b = median_time(lambda: solve_batch(G, s, t, P, m, ws=wb))
    rs = solve_seq(G, s, t, ws=wseq, trace=True)
    rb = solve_batch(G, s, t, P, m, ws=wb, trace=True)
    assert abs(rs.cost - rb.cost) < 1e-6 * rs.cost
    te_s = np.where(wseq.tick >= 0, (wseq.tick + 1) / rs.expanded * T_seq, np.inf)
    te_b = np.where(wb.tick >= 0, wb.tick / rb.rounds * T_b, np.inf)
    seq = Run(G, s, t, "seq", te_s, np.zeros(G.n_nodes, np.int8), wseq.tpar.copy(), T_seq,
              rs.expanded, rs.path(s, t), [TC[0]])
    bat = Run(G, s, t, "batch", te_b, wb.tthr.copy(), wb.tpar.copy(), T_b,
              rb.expanded, rb.path(s, t), TC[:P])
    print(f"{G.name}: T_seq={T_seq*1e3:.1f} ms  T_batch={T_b*1e3:.1f} ms  "
          f"speedup={T_seq/T_b:.2f}x  rondas={rb.rounds}  costo={rs.cost:.2f}")

    # ---- lupa: ventana sobre la ruta con más actividad a lo largo del tiempo --
    ZH, ZW = 19, 64
    NB = 400
    best, win = -1, None
    route = bat.path
    for i in range(0, len(route), 10):
        rc, cc = int(y[route[i]]), int(x[route[i]])
        r0 = min(max(rc - ZH // 2, 0), H - ZH)
        c0 = min(max(cc - ZW // 2, 0), W - ZW)
        inw = (y >= r0) & (y < r0 + ZH) & (x >= c0) & (x < c0 + ZW)
        score = -0.02 * abs(i - len(route) / 2)
        for run in (seq, bat):  # actividad de AMBOS algoritmos a lo largo del tiempo
            tt = run.te[inw]
            tt = tt[np.isfinite(tt)]
            score += len(set((tt / T_seq * NB).astype(int).tolist()))
        if score > best:
            best, win = score, (r0, c0)
    r0, c0 = win
    r1, c1 = r0 + ZH, c0 + ZW
    wn = np.nonzero((y >= r0) & (y < r1) & (x >= c0) & (x < c1))[0]
    in_win = np.zeros(G.n_nodes, bool)
    in_win[wn] = True
    wsegs = [[(x[u], y[u]), (x[v], y[v])] for u in wn
             for v in G.indices[G.indptr[u]:G.indptr[u + 1]] if in_win[v] and u < v]
    free = (G.cell_id >= 0).reshape(H, W)
    base = np.empty((H, W, 3))
    base[:] = to_rgb(OBST)
    base[free] = (1.0, 1.0, 1.0)
    crop = base[r0:r1, c0:c1]
    print(f"lupa: filas {r0}-{r1}, columnas {c0}-{c1} ({len(wn)} nodos)")
    for run in (seq, bat):
        tt = np.sort(run.te[wn][np.isfinite(run.te[wn])])
        if len(tt):
            print(f"  {run.name}: actividad en la lupa de {tt[0]*1e3:.1f} a {tt[-1]*1e3:.1f} ms "
                  f"(10-90 %: {tt[len(tt)//10]*1e3:.1f}-{tt[9*len(tt)//10]*1e3:.1f} ms, {len(tt)} nodos)")

    # ---- calendario de cuadros: normal + cámara lenta cuando hay actividad en la lupa
    dt = T_seq / a.base_frames
    fine = np.linspace(0, T_seq, 4001)
    act = np.zeros(len(fine), bool)
    for run in (seq, bat):
        tt = run.te[wn]
        tt = tt[np.isfinite(tt)]
        idx = np.clip(np.searchsorted(fine, tt), 0, len(fine) - 1)
        act[idx] = True
    act = np.convolve(act, np.ones(41), "same") > 0  # margen alrededor de la actividad
    taus, tau = [0.0], 0.0
    while tau < T_seq:
        slow = act[min(int(tau / T_seq * 4000), 4000)]
        tau = min(T_seq, tau + (dt / a.slow if slow else dt))
        taus.append(tau)
    # frames: (tau, tau_prev, overlay)
    frames = [(0.0, 0.0, "intro")] * int(FPS * 3.5)
    prev = 0.0
    paused_b = False
    for tau in taus[1:]:
        if not paused_b and tau >= T_b:
            frames.append((T_b, prev, None))
            frames += [(T_b, prev, "batch_done")] * int(FPS * 2.5)
            paused_b, prev = True, T_b
        frames.append((tau, prev, None))
        prev = tau
    frames += [(T_seq, prev, "seq_done")] * int(FPS * 2)
    frames += [(T_seq, prev, "end")] * int(FPS * 6)
    print(f"{len(frames)} cuadros = {len(frames)/FPS:.0f} s de video")

    # ---- figura --------------------------------------------------------------
    fig = plt.figure(figsize=(16, 9))
    fig.patch.set_facecolor("white")
    rows_y = [0.515, 0.10]
    hgt = 0.37
    ov_w = hgt * 9 / 16
    axes = []
    for ry in rows_y:
        ao = fig.add_axes([0.012, ry, ov_w, hgt])
        az = fig.add_axes([0.012 + ov_w + 0.012, ry, 0.976 - ov_w - 0.012, hgt])
        axes.append((ao, az))
    fig.text(0.012, 0.978, f"Búsqueda de la ruta óptima en Milán  ·  mapa real de Moving AI "
             f"(1024×1024, {G.n_nodes:,} nodos)", fontsize=17, fontweight="bold", color=INK, va="top")
    fig.text(0.012, 0.942, "Arriba: A* secuencial (1 hilo)   ·   Abajo: Batch A* paralelo "
             f"({P} hilos, lote k = {m}·{P} = {m*P})   ·   ambos sincronizados con el tiempo real medido",
             fontsize=11, color=INK2, va="top")
    speed_txt = fig.text(0.988, 0.978, "", fontsize=12, color=INK, ha="right", va="top", fontweight="bold")
    clock_txt = fig.text(0.988, 0.942, "", fontsize=11, color=INK2, ha="right", va="top")
    handles = [Line2D([], [], marker="o", ls="none", ms=10, mfc=TC[i], mec=INK, label=f"hilo {i}")
               for i in range(P)]
    handles += [Line2D([], [], marker="o", ls="none", ms=7, mfc="white", mec=INK, label="frontera (OPEN)"),
                Line2D([], [], marker="o", ls="none", ms=7, mfc=tint(TC[0]), mec="none", label="expandido"),
                Line2D([], [], color=EDGE, lw=1.4, label="padre → hijo"),
                Line2D([], [], color=INK, lw=1, marker=">", ms=5, label="candidato u → v"),
                Line2D([], [], color=PATH, lw=3, label="ruta óptima"),
                Line2D([], [], marker="o", ls="none", ms=9, mfc="white", mec=INK, mew=2, label="inicio"),
                Line2D([], [], marker="*", ls="none", ms=12, mfc=INK, mec="white", label="destino")]
    fig.legend(handles=handles, loc="lower center", ncol=(len(handles) + 1) // 2, frameon=False,
               fontsize=10, bbox_to_anchor=(0.5, 0.0), columnspacing=1.6)
    overlay = fig.text(0.5, 0.5, "", ha="center", va="center", fontsize=17, color=INK, zorder=50,
                       bbox=dict(boxstyle="round,pad=1.0", fc="white", ec=INK, lw=1.5, alpha=0.96))
    banners = [fig.text(0.012 + ov_w / 2, ry + hgt / 2, "", ha="center", va="center", fontsize=13,
                        fontweight="bold", color="white", zorder=40,
                        bbox=dict(boxstyle="round,pad=0.6", fc=PATH, ec="none", alpha=0.95))
               for ry in rows_y]

    overview_im = []
    for (ao, az), run, title in zip(axes, (seq, bat),
                                    ("A* secuencial — 1 hilo", f"Batch A* — {P} hilos")):
        im = ao.imshow(base, interpolation="antialiased")
        (line,) = ao.plot([], [], color=PATH, lw=2.2, zorder=4)
        ao.plot(x[s], y[s], "o", ms=8, mfc="white", mec=INK, mew=2, zorder=5)
        ao.plot(x[t], y[t], "*", ms=13, mfc=INK, mec="white", zorder=5)
        ao.add_patch(Rectangle((c0 - 0.5, r0 - 0.5), ZW, ZH, fill=False, ec=INK, lw=1.4, zorder=6))
        ao.text(c0 + ZW / 2, r0 - 8, "lupa", ha="center", va="bottom", fontsize=8, color=INK, zorder=6)
        ao.set_xticks([])
        ao.set_yticks([])
        ao.set_title(title, fontsize=12, fontweight="bold", color=INK, loc="left")
        info = ao.text(0.03, 0.03, "", transform=ao.transAxes, fontsize=9, color=INK, va="bottom",
                       family="Consolas", zorder=7,
                       bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#c2c2c2", lw=0.8))
        overview_im.append((im, line, info))
    window = 0.05 * T_seq

    def draw_overview(k, run, tau):
        im, line, info = overview_im[k]
        img = base.copy()
        done = run.te_grid <= tau
        img[done] = to_rgb(OLD)
        rec = done & (run.te_grid > tau - window)
        img[rec] = run.rec_rgb[rec]
        im.set_data(img)
        fin = tau >= run.T
        line.set_data((x[run.path], y[run.path]) if fin else ([], []))
        n = run.n_exp if fin else run.expanded_at(tau)
        txt = f"t = {min(tau, run.T)*1e3:6.1f} ms\nexpandidos: {n:,}"
        if run is bat:
            rr = rb.rounds if fin else int(tau / T_b * rb.rounds)
            txt += f"\nronda {rr:,} / {rb.rounds:,}"
        if fin:
            txt += "\nRUTA ENCONTRADA"
        info.set_text(txt)

    def draw_zoom(az, run, tau, tau0, title):
        az.clear()
        az.imshow(crop, extent=(c0 - 0.5, c1 - 0.5, r1 - 0.5, r0 - 0.5), interpolation="nearest", zorder=0)
        az.add_collection(LineCollection(wsegs, colors="#eeeeee", linewidths=0.6, zorder=1))
        te, reach = run.te[wn], run.reach[wn]
        closed = te <= tau
        opn = (~closed) & (reach <= tau)
        unseen = ~(closed | opn)
        cl = wn[closed]
        par = run.tpar[cl]
        ok = par >= 0
        tree = np.stack([np.stack([x[par[ok]], y[par[ok]]], 1), np.stack([x[cl[ok]], y[cl[ok]]], 1)], 1)
        az.add_collection(LineCollection(tree, colors=EDGE, linewidths=1.0, zorder=2))
        az.scatter(x[wn[unseen]], y[wn[unseen]], s=5, c="#cdcdcd", linewidths=0, zorder=3)
        cols = [tint(run.colors[run.thr[v] % len(run.colors)]) for v in cl]
        az.scatter(x[cl], y[cl], s=22, c=cols, linewidths=0, zorder=4)
        az.scatter(x[wn[opn]], y[wn[opn]], s=22, c="white", edgecolors=INK, linewidths=0.9, zorder=4)
        cur = wn[(te > tau0) & (te <= tau)] if tau > tau0 else np.array([], int)
        if len(cur):
            xs0, ys0, dxs, dys, acs = [], [], [], [], []
            for u in cur:
                cu = run.colors[run.thr[u] % len(run.colors)]
                for v in G.indices[G.indptr[u]:G.indptr[u + 1]]:
                    if run.te[v] > tau:
                        xs0.append(x[u])
                        ys0.append(y[u])
                        dxs.append((x[v] - x[u]) * 0.78)
                        dys.append((y[v] - y[u]) * 0.78)
                        acs.append(cu)
            if xs0:
                az.quiver(xs0, ys0, dxs, dys, color=acs, angles="xy", scale_units="xy", scale=1,
                          width=0.0018, headwidth=4.5, headlength=5, headaxislength=4.5, zorder=6)
            az.scatter(x[cur], y[cur], s=60, c=[run.colors[run.thr[u] % len(run.colors)] for u in cur],
                       edgecolors=INK, linewidths=0.9, zorder=7)
        if tau >= run.T:
            az.plot(x[run.path], y[run.path], color=PATH, lw=3.2, zorder=8, solid_capstyle="round")
        for v, mk, ms in ((s, "o", 11), (t, "*", 16)):
            if in_win[v]:
                az.plot(x[v], y[v], mk, ms=ms, mfc="white" if mk == "o" else INK, mec=INK, mew=2, zorder=9)
        az.set_xlim(c0 - 0.5, c1 - 0.5)
        az.set_ylim(r1 - 0.5, r0 - 0.5)
        az.set_xticks([])
        az.set_yticks([])
        az.set_aspect("auto")
        for sp in az.spines.values():
            sp.set_color(INK)
            sp.set_linewidth(1.4)
        az.set_title(title, fontsize=11, color=INK, loc="left")

    def update(i):
        tau, tau0, ov = frames[i]
        for k, run in enumerate((seq, bat)):
            draw_overview(k, run, tau)
            nact = int(((run.te[wn] > tau0) & (run.te[wn] <= tau)).sum()) if tau > tau0 else 0
            ttl = (f"Lupa ({ZW}×{ZH} celdas = {len(wn):,} vértices): "
                   + ("1 hilo" if run is seq else f"{P} hilos") +
                   f"  ·  expandiendo ahora en la lupa: {nact}")
            draw_zoom(axes[k][1], run, tau, tau0, ttl)
        step = (tau - tau0) if tau > tau0 else dt
        is_slow = step < dt * 0.99
        speed_txt.set_text(f"CÁMARA LENTA ×{a.slow:.0f}" if (is_slow and ov is None) else "velocidad normal")
        speed_txt.set_color(PATH if is_slow and ov is None else INK)
        clock_txt.set_text(f"tiempo real: {tau*1e3:6.1f} ms   ·   1 s de video ≈ {step*FPS*1e3:.1f} ms reales")
        banners[0].set_text(f"A* secuencial: ruta en {T_seq*1e3:.1f} ms" if ov in ("seq_done",) else "")
        banners[1].set_text(f"Batch A*: ruta en {T_b*1e3:.1f} ms\nel secuencial aún busca..."
                            if ov == "batch_done" else "")
        if ov == "intro":
            overlay.set_text("Batch A* paralelo vs A* secuencial\n\n"
                             f"Mismo mapa, mismo origen ○ y destino ★\n"
                             f"Arriba 1 hilo  ·  Abajo {P} hilos, {m*P} nodos por ronda\n"
                             "La lupa muestra cada vértice, la frontera y las expansiones")
        elif ov == "end":
            overlay.set_text(f"Resultado en el mapa de Milán\n\n"
                             f"A* secuencial:  {T_seq*1e3:6.1f} ms   ·   {rs.expanded:,} nodos expandidos\n"
                             f"Batch A* ({P} hilos):  {T_b*1e3:6.1f} ms   ·   {rb.expanded:,} nodos expandidos\n\n"
                             f"{T_seq/T_b:.2f}× más rápido  ·  misma ruta óptima (costo {rs.cost:.1f})")
        else:
            overlay.set_text("")
        overlay.set_visible(ov in ("intro", "end"))
        return []

    os.makedirs(RES, exist_ok=True)
    # cuadro fijo para el informe: instante en que termina Batch A*
    update(next(i for i, f in enumerate(frames) if f[2] == "batch_done"))
    fig.savefig(os.path.join(RES, "fig_presentacion.png"), dpi=110)
    if a.still:
        mid = len(frames) // 4
        update(mid)
        fig.savefig(os.path.join(RES, "fig_presentacion_medio.png"), dpi=110)
        return
    anim = FuncAnimation(fig, update, frames=len(frames), blit=False)
    mp4 = os.path.join(RES, "presentacion_ruta.mp4")
    anim.save(mp4, writer=FFMpegWriter(fps=FPS, codec="libx264", bitrate=6000,
                                       extra_args=["-pix_fmt", "yuv420p"]), dpi=120)
    plt.close(fig)
    gif = os.path.join(RES, "presentacion_ruta.gif")
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", mp4, "-vf",
                    "fps=10,scale=960:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128[p];"
                    "[b][p]paletteuse=dither=bayer:bayer_scale=4", gif], check=True)
    print("guardado:", os.path.abspath(mp4))
    print("guardado:", os.path.abspath(gif))


if __name__ == "__main__":
    main()
