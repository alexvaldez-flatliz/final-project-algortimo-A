"""Gráficas de escalabilidad fuerte y débil (results/scale_strong.csv, results/scale_weak.csv).

Fuerte (tamaño fijo, P = 1..24):
  fig_esc_fuerte_tiempo.png      tiempo paralelo T_P (y tiempo secuencial de referencia)
  fig_esc_fuerte_speedup.png     S = T_seq / T_P, con el máximo de cada tamaño marcado
  fig_esc_fuerte_eficiencia.png  E = S / P
  fig_esc_fuerte_mapa.png        mapa de calor del speedup (tamaño × hilos)
Débil (celdas por hilo constantes, lado n = n0·√P):
  fig_esc_debil.png              T_P, speedup escalado y eficiencia débil

Agregación: mediana de repeticiones; speedup por semilla contra el A* secuencial de
esa misma instancia; media entre semillas.
Uso:  python scripts/plot_scaling.py [--prefix ""]
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

RES = os.path.join(os.path.dirname(__file__), "..", "results")
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
RAMP = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]          # ordinal: tamaño creciente
RAMP2 = ["#338ced", "#0e3d7e"]
ALGOS = [("adaptive", "Batch A* adaptativo (propuesta)"), ("batch", "Batch A* m = 64")]
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans"], "font.size": 10,
    "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": AXIS, "xtick.color": INK2,
    "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 11, "axes.titleweight": "bold", "legend.frameon": False,
    "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight",
})


def load(name):
    df = pd.read_csv(os.path.join(RES, name))
    keys = ["group", "instance", "algo", "P", "m_param"]
    med = df.groupby(keys, as_index=False).median(numeric_only=True)
    med["key"] = med.group + "|" + med.instance  # una instancia puede estar en dos grupos
    ref = med[med.algo == "seq"].set_index("key")
    med["T_seq"] = med.key.map(ref.time_s)
    med["S"] = med.T_seq / med.time_s
    med["E"] = med.S / med.P
    med["overhead"] = med.expanded / med.key.map(ref.expanded)
    return med


def regions(ax, Ps):
    """Bandas: núcleos físicos (P ≤ 6), SMT (7-12) y sobresuscripción (> 12)."""
    x = np.arange(len(Ps))
    Ps = np.array(Ps)
    top = ax.get_ylim()[1]
    for lo, hi, col, txt in [(6, 12, "#f5f5f5", "SMT\n(hilos lógicos)"),
                             (12, 99, "#ebebeb", "sobre-\nsuscripción")]:
        idx = x[(Ps > lo) & (Ps <= hi)]
        if len(idx):
            ax.axvspan(idx[0] - 0.5, idx[-1] + 0.5, color=col, zorder=0, lw=0)
            ax.text((idx[0] + idx[-1]) / 2, top, txt, ha="center", va="top", fontsize=7.5, color=INK2)
    idx = x[Ps <= 6]
    ax.text((idx[0] + idx[-1]) / 2, top, "núcleos\nfísicos", ha="center", va="top", fontsize=7.5, color=INK2)
    ax.set_xticks(x, [str(p) for p in Ps])
    ax.set_xlim(-0.5, len(Ps) - 0.5)
    ax.set_xlabel("Hilos P")


def strong(prefix):
    med = load(f"{prefix}scale_strong.csv")
    d = med.groupby(["group", "algo", "P"], as_index=False).mean(numeric_only=True)
    sizes = sorted(d.group.unique(), key=lambda g: int(g.split("x")[0]))
    Ps = sorted(d[d.algo != "seq"].P.unique())
    pos = {p: i for i, p in enumerate(Ps)}
    colors = dict(zip(sizes, RAMP[-len(sizes):]))
    summary = []
    for metric, ylabel, fname in [("time_s", "Tiempo paralelo T_P (s, escala log)", "tiempo"),
                                  ("S", "Speedup  S = T_seq / T_P", "speedup"),
                                  ("E", "Eficiencia  E = S / P", "eficiencia")]:
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
        for ax, (algo, title) in zip(axes, ALGOS):
            if metric == "S":
                ax.plot(range(len(Ps)), Ps, ls="--", lw=1, color=INK2, label="ideal (S = P)")
                ax.axhline(1, color=AXIS, lw=1)
            if metric == "E":
                ax.axhline(1, ls="--", lw=1, color=INK2, label="ideal (E = 1)")
            for g in sizes:
                s = d[(d.group == g) & (d.algo == algo)].sort_values("P")
                xs = [pos[p] for p in s.P]
                ax.plot(xs, s[metric], lw=2, color=colors[g], marker="o", ms=4, label=g)
                if metric == "time_s":
                    tseq = d[(d.group == g) & (d.algo == "seq")].time_s.mean()
                    ax.axhline(tseq, color=colors[g], lw=1, ls=":")
                if metric == "S":
                    i = int(np.argmax(s.S.to_numpy()))
                    pk, sp = int(s.P.iloc[i]), float(s.S.iloc[i])
                    ax.plot(pos[pk], sp, "o", ms=10, mfc="white", mec=colors[g], mew=2.2, zorder=5)
                    ax.annotate(f"máx {sp:.2f}× (P={pk})", (pos[pk], sp), xytext=(6, 7),
                                textcoords="offset points", fontsize=8, color=INK, zorder=6, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
                    summary.append((algo, g, pk, sp, float(s.E.iloc[i]),
                                    float(s[s.P == Ps[-1]].S.iloc[0])))
            if metric == "time_s":
                ax.set_yscale("log")
            if metric == "S":
                ax.set_ylim(0, max(5.5, d[d.algo != "seq"].S.max() * 1.2))
            if metric == "E":
                ax.set_ylim(0, 1.08)
            ax.set_title(title)
            ax.set_ylabel(ylabel)
            regions(ax, Ps)
        h, lab = axes[0].get_legend_handles_labels()
        if metric == "time_s":
            h.append(plt.Line2D([], [], color=INK2, ls=":", lw=1))
            lab.append("A* secuencial (mismo color)")
        fig.legend(h, lab, loc="lower center", ncol=len(lab), fontsize=9, bbox_to_anchor=(0.5, -0.06),
                   title="grid aleatorio (35 % obstáculos)", title_fontsize=8)
        fig.suptitle({"time_s": "Escalabilidad fuerte — tiempo paralelo",
                      "S": "Escalabilidad fuerte — speedup (máximo marcado por tamaño)",
                      "E": "Escalabilidad fuerte — eficiencia"}[metric], fontsize=13, fontweight="bold", x=0.01,
                     ha="left")
        fig.tight_layout()
        fig.savefig(os.path.join(RES, f"fig_esc_fuerte_{fname}.png"))
        plt.close(fig)

    # Mapa de calor del speedup (propuesta)
    a = d[d.algo == "adaptive"].pivot(index="group", columns="P", values="S").reindex(sizes[::-1])
    cmap = LinearSegmentedColormap.from_list("azul", ["#f4f9ff", "#9dc8f7", "#338ced", "#0e3d7e"])
    fig, ax = plt.subplots(figsize=(11, 3.2))
    im = ax.imshow(a.to_numpy(), cmap=cmap, aspect="auto", vmin=0, vmax=np.nanmax(a.to_numpy()))
    for i in range(a.shape[0]):
        row = a.to_numpy()[i]
        jmax = int(np.nanargmax(row))
        for j, v in enumerate(row):
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9,
                    color="white" if v > 0.55 * np.nanmax(a.to_numpy()) else INK,
                    fontweight="bold" if j == jmax else "normal")
        ax.add_patch(plt.Rectangle((jmax - 0.5, i - 0.5), 1, 1, fill=False, ec=INK, lw=2))
    ax.set_xticks(range(a.shape[1]), [str(p) for p in a.columns])
    ax.set_yticks(range(a.shape[0]), a.index)
    ax.set_xlabel("Hilos P")
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="speedup", pad=0.01)
    ax.set_title("Speedup del Batch A* adaptativo por tamaño y número de hilos (recuadro = máximo de la fila)",
                 loc="left")
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "fig_esc_fuerte_mapa.png"))
    plt.close(fig)
    return summary


def weak(prefix):
    med = load(f"{prefix}scale_weak.csv")
    # cada instancia corresponde a un P (n = n0·√P): la referencia secuencial va en ese P
    p_of = med[med.algo != "seq"].groupby("key").P.first()
    med["P"] = med.key.map(p_of).fillna(med.P).astype(int)
    d = med.groupby(["group", "algo", "P"], as_index=False).mean(numeric_only=True)
    groups = sorted(d.group.unique(), key=lambda g: int(g.split("x")[0]))
    colors = dict(zip(groups, RAMP2[-len(groups):]))
    Ps = sorted(d[d.algo != "seq"].P.unique())
    pos = {p: i for i, p in enumerate(Ps)}
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    rows = []
    for g in groups:
        for algo, ls, lab in [("adaptive", "-", "adaptativo"), ("batch", "--", "m = 64")]:
            s = d[(d.group == g) & (d.algo == algo)].sort_values("P")
            xs = [pos[p] for p in s.P]
            T1 = float(s[s.P == 1].time_s.iloc[0])
            Ew = T1 / s.time_s                       # eficiencia débil clásica
            axes[0].plot(xs, s.time_s, ls=ls, lw=2, color=colors[g], marker="o", ms=4, label=f"{g}, {lab}")
            axes[1].plot(xs, s.S, ls=ls, lw=2, color=colors[g], marker="o", ms=4, label=f"{g}, {lab}")
            axes[2].plot(xs, Ew, ls=ls, lw=2, color=colors[g], marker="o", ms=4, label=f"{g}, {lab}")
            if algo == "adaptive":
                i = int(np.argmax(s.S.to_numpy()))
                axes[1].plot(xs[i], s.S.iloc[i], "o", ms=10, mfc="white", mec=colors[g], mew=2.2, zorder=5)
                axes[1].annotate(f"máx {s.S.iloc[i]:.2f}× (P={int(s.P.iloc[i])})", (xs[i], s.S.iloc[i]),
                                 xytext=(6, 7), textcoords="offset points", fontsize=8, zorder=6, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
                for _, r in s.iterrows():
                    rows.append((g, int(r.P), r.V, r.T_seq, r.time_s, r.S, T1 / r.time_s))
        sq = d[(d.group == g) & (d.algo == "seq")].sort_values("P")
        axes[0].plot([pos[p] for p in sq.P], sq.time_s, ls=":", lw=1.5, color=colors[g], marker="s", ms=3,
                     label=f"{g}, A* secuencial")
    axes[1].plot(range(len(Ps)), Ps, ls="--", lw=1, color=INK2, label="ideal (S = P)")
    axes[2].axhline(1, ls="--", lw=1, color=INK2, label="ideal")
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Tiempo (s, log) — ideal: constante")
    axes[1].set_ylabel("Speedup escalado  T_seq(n_P) / T_P(n_P)")
    axes[2].set_ylabel("Eficiencia débil  T_1(n_0) / T_P(n_P)")
    axes[1].set_ylim(0, max(5.5, d[d.algo != "seq"].S.max() * 1.25))
    axes[2].set_ylim(0, 1.1)
    for ax, ttl in zip(axes, ["Tiempo paralelo", "Speedup escalado (Gustafson)", "Eficiencia débil"]):
        ax.set_title(ttl)
        regions(ax, Ps)
    h, lab = axes[0].get_legend_handles_labels()
    h2, lab2 = axes[1].get_legend_handles_labels()
    fig.legend(h + h2[-1:], lab + lab2[-1:], loc="lower center", ncol=4, fontsize=8.5,
               bbox_to_anchor=(0.5, -0.12))
    fig.suptitle("Escalabilidad débil — los datos crecen con los hilos: grid de lado n = n0·√P "
                 "(celdas por hilo constantes)", fontsize=13, fontweight="bold", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "fig_esc_debil.png"))
    plt.close(fig)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="")
    a = ap.parse_args()
    out = ["# Escalabilidad fuerte y débil", ""]
    if os.path.exists(os.path.join(RES, f"{a.prefix}scale_strong.csv")):
        out += ["## Fuerte: máximo speedup por tamaño", "",
                "| variante | grid | P del máximo | S máx | E en el máximo | S con P máx |", "|---|---|---|---|---|---|"]
        for algo, g, pk, sp, e, slast in strong(a.prefix):
            out.append(f"| {algo} | {g} | {pk} | {sp:.2f} | {e:.2f} | {slast:.2f} |")
        out.append("")
    if os.path.exists(os.path.join(RES, f"{a.prefix}scale_weak.csv")):
        out += ["## Débil (adaptativo)", "", "| base por hilo | P | V | T_seq (s) | T_P (s) | S escalado | E débil |",
                "|---|---|---|---|---|---|---|"]
        for g, P, V, ts, tp, S, ew in weak(a.prefix):
            out.append(f"| {g} | {P} | {V:,.0f} | {ts:.2f} | {tp:.2f} | {S:.2f} | {ew:.2f} |")
    with open(os.path.join(RES, "summary_escalabilidad.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
