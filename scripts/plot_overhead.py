"""Overhead paralelo T_o = P·T_P − T_seq y fracción serial de Karp-Flatt (fuerte y débil, adaptativo).

Uso:  python scripts/plot_overhead.py      Salida: results/fig_esc_overhead.png
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from tables import metrics, RES  # noqa: E402
from plot_scaling import regions, RAMP, RAMP2, INK2  # noqa: E402  (aplica el mismo estilo)


def main():
    st = metrics(pd.read_csv(os.path.join(RES, "scale_strong.csv")))
    wk = metrics(pd.read_csv(os.path.join(RES, "scale_weak.csv")), weak=True)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex="col")
    for col, (d, title, ramp) in enumerate([(st, "Fuerte (tamaño fijo)", RAMP), (wk, "Débil (n = n0·√P)", RAMP2)]):
        d = d[d.algo == "adaptive"]
        Ps = sorted(d.P.unique())
        pos = {p: i for i, p in enumerate(Ps)}
        groups = list(dict.fromkeys(d.sort_values("orden").group))
        for g, c in zip(groups, ramp[-len(groups):]):
            s = d[d.group == g].sort_values("P")
            x = s.P.map(pos)
            axes[0, col].plot(x, s.T_o.clip(lower=1e-3), "-o", ms=4, lw=2, color=c, label=g)
            k = s[s.P > 1]
            axes[1, col].plot(k.P.map(pos), k.e_KF, "-o", ms=4, lw=2, color=c, label=g)
        axes[0, col].set_yscale("log")
        axes[0, col].set_ylabel("Overhead T_o = P·T_P − T_seq (s, log)")
        axes[0, col].set_title(f"{title}: overhead paralelo")
        axes[1, col].set_ylabel("Fracción serial Karp-Flatt e")
        axes[1, col].set_ylim(0, None)
        axes[1, col].set_title(f"{title}: fracción serial experimental")
        for r in range(2):
            regions(axes[r, col], Ps)
            axes[r, col].legend(fontsize=8, loc="upper left", bbox_to_anchor=(0, 0.88))
        axes[0, col].set_xlabel("")
    fig.suptitle("Overhead del Batch A* adaptativo: crece con P y se dispara en sobresuscripción",
                 fontsize=13, fontweight="bold", x=0.01, ha="left")
    fig.text(0.01, 0.005, "e constante → el límite es una parte serial fija (Amdahl); e creciente → el overhead "
             "crece con P (sincronización, ancho de banda, SMT/sobresuscripción).", fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    out = os.path.join(RES, "fig_esc_overhead.png")
    fig.savefig(out)
    print("guardado:", os.path.abspath(out))


if __name__ == "__main__":
    main()
