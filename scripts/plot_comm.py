"""Tiempo de comunicación y sincronización entre hilos (Batch A* adaptativo).

En memoria compartida la comunicación es implícita. Descomposición de T_P (tiempos de pared, TSC):
  cómputo      = trabajo de expansión (región A) / P
  buzones      = intercambio y reducción de candidatos entre hilos (región B) / P
  espera       = (pared A + pared B) − (trabajo A + trabajo B)/P  -> barreras + desbalance
  serial       = T_P − pared A − pared B  -> parada (f_min global), inicialización, fork/join
comunicación + sincronización = buzones + espera + serial

Uso:  python scripts/plot_comm.py      Salida: results/fig_esc_comunicacion.png
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from plot_scaling import regions, RAMP, RAMP2, INK2, RES  # noqa: E402

PARTS = [("comp", "cómputo (expansión)", "#c2c2c2"), ("buz", "intercambio de candidatos (buzones)", "#84b9f3"),
         ("sync", "espera en barreras", "#1b64be"), ("rest", "serial (parada, inicio)", "#0e3d7e")]


def load(name):
    d = pd.read_csv(os.path.join(RES, name))
    d = d[d.algo == "adaptive"]
    m = d.groupby(["group", "instance", "P"], as_index=False).median(numeric_only=True)
    m["comp"] = m.busyA_s / m.P
    m["buz"] = m.busyB_s / m.P
    m["sync"] = (m.A_s + m.B_s) - (m.busyA_s + m.busyB_s) / m.P
    m["rest"] = m.time_s - m.A_s - m.B_s
    m["comm"] = m.buz + m.sync + m.rest
    m["pct"] = 100 * m.comm / m.time_s
    m["us_round"] = (m.sync + m.serial_s) / m.rounds * 1e6
    g = m.groupby(["group", "P"], as_index=False).mean(numeric_only=True)
    g["orden"] = g.group.str.extract(r"^(\d+)")[0].astype(int)
    return g.sort_values(["orden", "P"])


def main():
    st, wk = load("scale_strong.csv"), load("scale_weak.csv")
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.4))
    for ax, d, g, title in [(axes[0, 0], st, "8192x8192", "Fuerte, grid 8192²: composición de T_P"),
                            (axes[0, 1], wk, "2048x2048 por hilo", "Débil, 2048² por hilo: composición de T_P")]:
        s = d[d.group == g]
        Ps = list(s.P)
        x = np.arange(len(Ps))
        bottom = np.zeros(len(Ps))
        for key, lab, c in PARTS:
            ax.bar(x, s[key], bottom=bottom, color=c, width=0.72, label=lab, edgecolor="white", lw=1)
            bottom += s[key].to_numpy()
        for xi, tot, pc in zip(x, bottom, s.pct):
            ax.text(xi, tot, f"{pc:.0f}%", ha="center", va="bottom", fontsize=7.5, color=INK2)
        ax.set_ylabel("Tiempo paralelo T_P (s)")
        ax.set_ylim(0, bottom.max() * 1.18)
        ax.set_title(title)
        regions(ax, Ps)
        ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 0.86), ncol=2)
    for d, ramp, ls in [(st, RAMP, "-"), (wk, RAMP2, "--")]:
        groups = list(dict.fromkeys(d.group))
        Ps = sorted(st.P.unique())
        pos = {p: i for i, p in enumerate(Ps)}
        for g, c in zip(groups, ramp[-len(groups):]):
            s = d[d.group == g]
            lab = ("fuerte " if ls == "-" else "débil ") + g
            axes[1, 0].plot(s.P.map(pos), s.pct, ls, marker="o", ms=4, lw=2, color=c, label=lab)
            axes[1, 1].plot(s.P.map(pos), s.us_round, ls, marker="o", ms=4, lw=2, color=c, label=lab)
    axes[1, 0].set_ylabel("Comunicación + sincronización (% de T_P)")
    axes[1, 0].set_ylim(0, 100)
    axes[1, 0].set_title("Fracción de T_P que no es cómputo")
    axes[1, 1].set_yscale("log")
    axes[1, 1].set_ylabel("Barreras + parada por ronda (µs, log)")
    axes[1, 1].set_title("Costo de sincronizar una ronda")
    for ax in axes[1]:
        regions(ax, Ps)
        ax.legend(fontsize=7.5, loc="lower right", ncol=2)
    fig.suptitle("Comunicación entre hilos: crece con P y domina pasados los 12 hilos (Batch A* adaptativo)",
                 fontsize=13, fontweight="bold", x=0.01, ha="left")
    fig.tight_layout()
    out = os.path.join(RES, "fig_esc_comunicacion.png")
    fig.savefig(out)
    print("guardado:", os.path.abspath(out))


if __name__ == "__main__":
    main()
