"""Genera las figuras y la tabla resumen a partir de results/*.csv.

Uso:  python scripts/plot.py            -> results/fig_*.png y results/summary.md
Agregación: mediana de las repeticiones por configuración; speedup por semilla
contra la mediana de A* secuencial de esa misma instancia; luego media entre semillas.
"""
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.ticker  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

RES = os.path.join(os.path.dirname(__file__), "..", "results")

# Paleta categórica validada (orden fijo) y tinta del gráfico.
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SEQ = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0e3d7e"]  # rampa ordinal azul

SERIES = {  # etiqueta -> color (la identidad sigue a la entidad, no al rango)
    "batch m=32": C[0], "batch m=128": C[1], "adaptativo": C[2], "OPEN global m=64": C[3],
}

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans"],
    "font.size": 10, "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": AXIS,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 11, "axes.axisbelow": True, "axes.titleweight": "bold", "legend.frameon": False,
    "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight",
})


def load(suite):
    path = os.path.join(RES, f"{suite}.csv")
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    df["base"] = df["instance"].str.split("/").str[0]
    return df


def label_of(row):
    if row.algo == "seq":
        return "seq"
    if row.algo == "adaptive":
        return "adaptativo"
    if row.algo == "global":
        return f"OPEN global m={row.m_param}"
    return f"batch m={row.m_param}"


def aggregate(df):
    """Mediana por configuración y speedup/eficiencia/sobrecosto contra seq."""
    df = df.copy()
    df["series"] = df.apply(label_of, axis=1)
    keys = ["instance", "base", "series", "algo", "P", "m_param"]
    med = df.groupby(keys, as_index=False).median(numeric_only=True)
    ref = med[med.algo == "seq"].set_index("instance")
    med["S"] = med.instance.map(ref.time_s) / med.time_s
    med["E"] = med.S / med.P
    med["overhead"] = med.expanded / med.instance.map(ref.expanded)
    med["seq_time"] = med.instance.map(ref.time_s)
    return med


def by_seed_mean(med, keys):
    return med.groupby(keys, as_index=False).mean(numeric_only=True)


def style_P_axis(ax, Ps):
    ax.set_xticks(Ps)
    ax.axvline(6, color=AXIS, lw=1, ls=":", zorder=0)
    ax.text(6.15, ax.get_ylim()[1] * 0.97, "6 núcleos\nfísicos", color=INK2, fontsize=8, va="top")


def direct_label(ax, x, y, text, color):
    ax.annotate(text, (x, y), xytext=(6, 0), textcoords="offset points", va="center",
                fontsize=8, color=INK)
    ax.plot([x], [y], "o", ms=6, color=color, mec="white", mew=1.5, zorder=5)


# --------------------------------------------------------------------------- #
def fig_strong(med):
    agg = by_seed_mean(med[med.algo != "seq"], ["base", "series", "P"])
    bases = sorted(agg.base.unique())
    for metric, ylabel, fname in [("S", "Speedup  T_seq / T_P", "fig_strong_speedup.png"),
                                  ("E", "Eficiencia  S / P", "fig_strong_efficiency.png"),
                                  ("overhead", "Nodos expandidos / A* secuencial",
                                   "fig_strong_overhead.png")]:
        fig, axes = plt.subplots(1, len(bases), figsize=(5.2 * len(bases), 3.8), squeeze=False)
        for ax, base in zip(axes[0], bases):
            d = agg[agg.base == base]
            Ps = sorted(d.P.unique())
            if metric == "S":
                ax.plot(Ps, Ps, ls="--", lw=1, color=INK2, label="ideal (S = P)")
            if metric == "E":
                ax.axhline(1.0, ls="--", lw=1, color=INK2, label="ideal (E = 1)")
            if metric == "overhead":
                ax.axhline(1.0, ls="--", lw=1, color=INK2, label="A* secuencial")
            for name, color in SERIES.items():
                s = d[d.series == name].sort_values("P")
                if s.empty:
                    continue
                ax.plot(s.P, s[metric], lw=2, color=color, marker="o", ms=4, label=name)
            if metric == "S":
                ax.set_ylim(0, max(4.5, d.S.max() * 1.15))
            ax.set_title(base)
            ax.set_xlabel("Hilos P")
            ax.set_ylabel(ylabel)
            style_P_axis(ax, Ps)
        axes[0][0].legend(loc="upper left", fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(RES, fname))
        plt.close(fig)


def fig_phases(med):
    """Descomposición del tiempo de pared de la búsqueda: serial / útil / ocioso."""
    d0 = med[med.series.isin(["adaptativo", "OPEN global m=64"])]
    base = sorted(d0.base.unique())[0]
    d0 = by_seed_mean(d0[d0.base == base], ["series", "P"])
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.8), sharey=True)
    for ax, name in zip(axes, ["adaptativo", "OPEN global m=64"]):
        d = d0[d0.series == name].sort_values("P")
        P = d.P.to_numpy()
        serial = d.serial_s.to_numpy()
        par = (d.A_s + d.B_s).to_numpy()
        useful = ((d.busyA_s + d.busyB_s) / d.P).to_numpy()
        idle = np.maximum(par - useful, 0)
        x = np.arange(len(P))
        parts = [("trabajo útil paralelo", useful, C[0]), ("espera / barreras", idle, C[1]),
                 ("serial (fases 1 y 4)", serial, C[2])]
        bottom = np.zeros(len(P))
        for lbl, vals, col in parts:
            ax.bar(x, vals, 0.62, bottom=bottom, color=col, label=lbl, edgecolor="white", linewidth=1)
            bottom += vals
        ax.set_xticks(x, [str(p) for p in P])
        ax.set_xlabel("Hilos P")
        ax.set_title(f"{name} — {base}")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Tiempo de búsqueda (s)")
    axes[0].legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "fig_phases.png"))
    plt.close(fig)


def fig_ksweep(med):
    d = med[med.algo.isin(["batch", "adaptive"])]
    bases = sorted(d.base.unique())
    fig, axes = plt.subplots(len(bases), 2, figsize=(10.4, 3.4 * len(bases)), squeeze=False)
    for row, base in zip(axes, bases):
        db = d[d.base == base]
        for j, (metric, ylabel) in enumerate([("S", "Speedup vs A* secuencial"),
                                              ("overhead", "Nodos expandidos / A* secuencial")]):
            ax = row[j]
            for P, color in [(1, C[0]), (6, C[1])]:
                s = by_seed_mean(db[(db.P == P) & (db.algo == "batch")], ["m_param"])
                s["m"] = s.m_param.astype(int)
                s = s.sort_values("m")
                ax.plot(s.m, s[metric], lw=2, color=color, marker="o", ms=4, label=f"batch, P={P}")
                a = by_seed_mean(db[(db.P == P) & (db.algo == "adaptive")], ["P"])
                if not a.empty:
                    ax.plot(a.m_avg, a[metric], marker="D", ms=8, ls="none", color=color,
                            mec=INK, mew=1, label=f"adaptativo, P={P} (m medio)")
            ax.set_xscale("log", base=2)
            ax.set_xlabel("Nodos por hilo y ronda, m  (lote k = m·P)")
            ax.set_ylabel(ylabel)
            ax.set_title(base)
            if metric == "overhead":
                ax.set_yscale("log")
                ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
                ax.yaxis.set_minor_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
        row[0].legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "fig_ksweep.png"))
    plt.close(fig)


def fig_weak(med):
    d = by_seed_mean(med[med.series.isin(["batch m=64", "adaptativo"])], ["base", "series", "P"])
    d["n"] = d.base.str.split("-").str[1].astype(int)
    sizes = sorted(d.n.unique())
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.8))
    ax = axes[0]
    ramp = SEQ[-len(sizes):] if len(sizes) <= len(SEQ) else SEQ
    for n, color in zip(sizes, ramp):
        s = d[(d.n == n) & (d.series == "adaptativo")].sort_values("P")
        ax.plot(s.P, s.E, lw=2, color=color, marker="o", ms=4, label=f"{n}×{n}")
    ax.axhline(1, ls="--", lw=1, color=INK2)
    ax.set_xticks(sorted(d.P.unique()))
    ax.set_xlabel("Hilos P")
    ax.set_ylabel("Eficiencia  S / P")
    ax.set_title("Isoeficiencia (adaptativo): E crece con el tamaño")
    ax.legend(title="grid", fontsize=8, title_fontsize=8)
    ax = axes[1]
    for name, color in [("batch m=64", C[0]), ("adaptativo", C[2])]:
        s = d[(d.series == name) & (d.P == d.P.max())].sort_values("V")
        ax.plot(s.V, s.S, lw=2, color=color, marker="o", ms=4, label=f"{name}, P={d.P.max()}")
    ax.set_xscale("log")
    ax.set_xlabel("Nodos del grafo V")
    ax.set_ylabel("Speedup vs A* secuencial")
    ax.set_title("Speedup vs tamaño del problema")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "fig_weak.png"))
    plt.close(fig)


def fig_memory(med):
    d = by_seed_mean(med[(med.series.isin(["seq", "adaptativo"])) & (med.P.isin([1, 6]))],
                     ["base", "series", "P"])
    fig, ax = plt.subplots(figsize=(5.4, 3.8))
    g = d[d.series == "seq"].sort_values("V")
    ax.plot(g.V, g.graph_mb, lw=2, color=C[0], marker="o", ms=4, label="grafo CSR")
    ax.plot(g.V, g.state_mb, lw=2, color=C[1], marker="o", ms=4, label="estado A* secuencial")
    b = d[(d.series == "adaptativo") & (d.P == 6)].sort_values("V")
    ax.plot(b.V, b.state_mb, lw=2, color=C[2], marker="o", ms=4, label="estado Batch A* (P=6)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Nodos del grafo V")
    ax.set_ylabel("Memoria (MiB)")
    ax.set_title("Uso de memoria (lineal en V)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "fig_memory.png"))
    plt.close(fig)


def fig_real(med):
    d = med[med.algo != "seq"]
    Pbest = 6
    d = d[d.P == Pbest]
    insts = d.sort_values("seq_time").instance.unique()
    fig, ax = plt.subplots(figsize=(7.2, 0.42 * len(insts) + 1.2))
    y = np.arange(len(insts))
    h = 0.38
    for k, (name, color) in enumerate([("batch m=32", C[0]), ("adaptativo", C[2])]):
        s = d[d.series == name].set_index("instance").reindex(insts)
        ax.barh(y + (k - 0.5) * h, s.S, h * 0.92, color=color, label=name)
    seq = d.groupby("instance").seq_time.first().reindex(insts)
    ax.set_yticks(y, [f"{i}  ({seq[i]*1e3:.0f} ms seq)" for i in insts], fontsize=8)
    ax.axvline(1, color=INK2, lw=1, ls="--")
    ax.set_xlabel(f"Speedup vs A* secuencial (P={Pbest})")
    ax.set_title("Instancias reales: ciudades (Moving AI) y red vial de Lima (OSM)")
    ax.grid(axis="y", visible=False)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "fig_real.png"))
    plt.close(fig)


def summary(meds):
    lines = ["# Resumen de resultados", "",
             "Mediana de repeticiones; speedup S = T_seq / T_P; eficiencia E = S/P; "
             "sobrecosto = nodos expandidos / A* secuencial. Media entre semillas.", ""]
    for suite, med in meds.items():
        d = by_seed_mean(med, ["base", "series", "P"])
        lines += [f"## {suite}", "", "| instancia | variante | P | T (ms) | S | E | sobrecosto | rondas |",
                  "|---|---|---|---|---|---|---|---|"]
        for _, r in d.sort_values(["base", "series", "P"]).iterrows():
            lines.append(f"| {r.base} | {r.series} | {int(r.P)} | {r.time_s*1e3:.1f} | {r.S:.2f} | "
                         f"{r.E:.2f} | {r.overhead:.2f} | {r.rounds:.0f} |")
        lines.append("")
    with open(os.path.join(RES, "summary.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))


def main():
    meds = {}
    for suite, figs in [("strong", [fig_strong, fig_phases]), ("ksweep", [fig_ksweep]),
                        ("weak", [fig_weak, fig_memory]), ("real", [fig_real])]:
        df = load(suite)
        if df is None:
            print("sin datos:", suite)
            continue
        med = aggregate(df)
        meds[suite] = med
        for f in figs:
            f(med)
            print("ok", f.__name__)
    summary(meds)
    print("figuras en", os.path.abspath(RES), ":", [os.path.basename(p) for p in glob.glob(os.path.join(RES, "*.png"))])


if __name__ == "__main__":
    main()
