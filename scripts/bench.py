"""Suite de experimentos. Cada fila del CSV es una ejecución medida.

Suites:
  strong  escalabilidad fuerte: instancia fija, P variable (seq, batch m fijo, adaptativo, global)
  ksweep  compromiso del tamaño de lote: P fijo, m variable
  weak    isoeficiencia: tamaño de grid creciente × P
  real    instancias reales: Moving AI street (ciudades) y red vial de Lima (OSM)

Uso:
  python scripts/bench.py strong ksweep weak real      # todo (~30-40 min)
  python scripts/bench.py strong --quick               # versión corta
Metodología: 1 ejecución de calentamiento (JIT + caché) y `reps` mediciones por
configuración; el análisis usa la mediana. Se valida el costo contra A* secuencial.
"""
import argparse
import csv
import os
import platform
import sys
import time

import numba
import psutil

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pastar import solve_seq, solve_batch, solve_global, BatchWorkspace, SeqWorkspace  # noqa: E402
from pastar.instances import build  # noqa: E402

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
FIELDS = ["suite", "group", "instance", "V", "E", "algo", "P", "m_param", "m_avg", "rep", "cost",
          "time_s", "search_s", "init_s", "expanded", "reopened", "generated", "rounds",
          "serial_s", "A_s", "B_s", "serial_upd_s", "busyA_s", "busyB_s", "idle_frac",
          "imbalance", "state_mb", "graph_mb", "rss_mb"]
PROC = psutil.Process()


class Writer:
    def __init__(self, suite):
        os.makedirs(RESULTS, exist_ok=True)
        self.path = os.path.join(RESULTS, f"{suite}.csv")
        self.fh = open(self.path, "w", newline="")
        self.w = csv.DictWriter(self.fh, FIELDS)
        self.w.writeheader()
        self.suite = suite

    def add(self, label, G, r, m_param, rep, group=""):
        ph, bz = r.phase_s, r.busy_s
        self.w.writerow(dict(
            suite=self.suite, group=group, instance=label, V=G.n_nodes, E=G.n_edges, algo=r.algo, P=r.P,
            m_param=m_param, m_avg=round(r.m, 2), rep=rep, cost=r.cost, time_s=r.time_s,
            search_s=r.search_s, init_s=r.init_s, expanded=r.expanded, reopened=r.reopened,
            generated=r.generated, rounds=r.rounds, serial_s=ph.get("serial", 0),
            A_s=ph.get("A", 0), B_s=ph.get("B", 0), serial_upd_s=ph.get("serial_upd", 0),
            busyA_s=bz.get("A", 0), busyB_s=bz.get("B", 0), idle_frac=r.idle_frac,
            imbalance=r.imbalance, state_mb=r.state_bytes / 2**20, graph_mb=r.graph_bytes / 2**20,
            rss_mb=PROC.memory_info().rss / 2**20))
        self.fh.flush()


def measure(fn, reps):
    fn()  # calentamiento
    return [fn() for _ in range(reps)]


def check(r, ref):
    if abs(r.cost - ref.cost) > 1e-6 * max(1.0, ref.cost):
        raise AssertionError(f"{r.algo} P={r.P}: costo {r.cost} != {ref.cost}")


def run_config(W, label, G, s, t, ref, algo, P, m, reps, group=""):
    if algo == "batch":
        ws = BatchWorkspace(G, P, m)
        fn = lambda: solve_batch(G, s, t, P, m, ws=ws)  # noqa: E731
    elif algo == "adaptive":
        ws = BatchWorkspace(G, P, 512)
        fn = lambda: solve_batch(G, s, t, P, 32, adapt=True, m_max=512, ws=ws)  # noqa: E731
    elif algo == "global":
        ws = BatchWorkspace(G, P, m, global_open=True)
        fn = lambda: solve_global(G, s, t, P, m, ws=ws)  # noqa: E731
    else:
        raise ValueError(algo)
    rs = measure(fn, reps)
    for i, r in enumerate(rs):
        check(r, ref)
        W.add(label, G, r, m if algo != "adaptive" else "auto", i, group)
    med = sorted(x.time_s for x in rs)[len(rs) // 2]
    print(f"  {algo:8s} P={P:2d} m={m if algo != 'adaptive' else 'auto':>4} "
          f"T={med*1e3:9.1f} ms  S={ref.time_s/med:5.2f}  exp x{rs[0].expanded/max(ref.expanded,1):.2f}",
          flush=True)
    return rs


def seq_ref(W, label, G, s, t, reps, group=""):
    ws = SeqWorkspace(G)
    rs = measure(lambda: solve_seq(G, s, t, ws=ws), reps)
    for i, r in enumerate(rs):
        W.add(label, G, r, 1, i, group)
    ref = sorted(rs, key=lambda r: r.time_s)[len(rs) // 2]
    print(f"[{label}] V={G.n_nodes:,} E={G.n_edges:,}  seq T={ref.time_s*1e3:.1f} ms "
          f"cost={ref.cost:.2f} exp={ref.expanded:,}", flush=True)
    return ref


def suite_strong(a):
    W = Writer("strong")
    insts = ["random-2048", "rooms-2048"] if a.quick else ["random-4096", "rooms-2048"]
    Ps = [1, 2, 4, 6] if a.quick else [1, 2, 3, 4, 5, 6, 8, 10, 12]
    for name in insts:
        for seed in range(a.seeds):
            G, s, t, label = build(name, seed)
            ref = seq_ref(W, label, G, s, t, a.reps)
            for P in Ps:
                for m in (32, 128):
                    run_config(W, label, G, s, t, ref, "batch", P, m, a.reps)
                run_config(W, label, G, s, t, ref, "adaptive", P, 16, a.reps)
                run_config(W, label, G, s, t, ref, "global", P, 64, a.reps)


def suite_ksweep(a):
    W = Writer("ksweep")
    insts = ["random-2048"] if a.quick else ["random-4096", "rooms-2048"]
    ms = [1, 4, 16, 64, 256] if a.quick else [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
    for name in insts:
        for seed in range(a.seeds):
            G, s, t, label = build(name, seed)
            ref = seq_ref(W, label, G, s, t, a.reps)
            for P in (1, 6):
                for m in ms:
                    run_config(W, label, G, s, t, ref, "batch", P, m, a.reps)
                run_config(W, label, G, s, t, ref, "adaptive", P, 16, a.reps)


def suite_weak(a):
    W = Writer("weak")
    sizes = [512, 1024, 2048] if a.quick else [512, 1024, 2048, 4096, 8192]
    for n in sizes:
        for seed in range(a.seeds):
            G, s, t, label = build(f"random-{n}", seed)
            ref = seq_ref(W, label, G, s, t, a.reps)
            for P in (1, 2, 4, 6):
                run_config(W, label, G, s, t, ref, "batch", P, 64, a.reps)
                run_config(W, label, G, s, t, ref, "adaptive", P, 16, a.reps)
            del G


def suite_real(a):
    W = Writer("real")
    names = [f"street-{i}" for i in range(0, 30, 3)][: (3 if a.quick else 10)]
    names.append("lima")
    for name in names:
        seeds = range(a.seeds) if name == "lima" else [0]
        for seed in seeds:
            try:
                G, s, t, label = build(name, seed)
            except FileNotFoundError as e:
                print("omitido:", e)
                break
            ref = seq_ref(W, label, G, s, t, a.reps)
            for P in (1, 2, 4, 6, 8, 12):
                run_config(W, label, G, s, t, ref, "batch", P, 32, a.reps)
                run_config(W, label, G, s, t, ref, "adaptive", P, 16, a.reps)


# --------------------------------------------------------------------------- #
# Campañas de escalabilidad extendidas (hasta sobresuscripción de hilos)
# Ejecutar con NUMBA_NUM_THREADS=24 para poder pasar de 12 hilos lógicos.
# --------------------------------------------------------------------------- #
P_SCALE = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 16, 24]


def _ps(limit=None):
    mx = numba.config.NUMBA_NUM_THREADS
    ps = [p for p in P_SCALE if p <= mx and (limit is None or p <= limit)]
    if mx < 24:
        print(f"aviso: NUMBA_NUM_THREADS={mx}; se omiten P > {mx}", flush=True)
    return ps


def suite_scale_strong(a):
    """Escalabilidad fuerte: tamaño fijo, P de 1 a 24, cuatro tamaños de grid."""
    W = Writer("scale_strong")
    sizes = [1024, 2048] if a.quick else [1024, 2048, 4096, 8192]
    for n in sizes:
        for seed in range(a.seeds):
            G, s, t, label = build(f"random-{n}", seed)
            grp = f"{n}x{n}"
            ref = seq_ref(W, label, G, s, t, a.reps, grp)
            for P in _ps():
                run_config(W, label, G, s, t, ref, "adaptive", P, 32, a.reps, grp)
                run_config(W, label, G, s, t, ref, "batch", P, 64, a.reps, grp)
            del G


def suite_scale_weak(a):
    """Escalabilidad débil: celdas por hilo constantes (lado n = n0·sqrt(P))."""
    W = Writer("scale_weak")
    bases = [(1024, None)] if a.quick else [(1024, None), (2048, 16)]
    for n0, plim in bases:
        for P in _ps(plim):
            n = int(round(n0 * P ** 0.5))
            for seed in range(a.seeds):
                G, s, t, label = build(f"random-{n}", seed)
                grp = f"{n0}x{n0} por hilo"
                ref = seq_ref(W, label, G, s, t, a.reps, grp)
                run_config(W, label, G, s, t, ref, "adaptive", P, 32, a.reps, grp)
                run_config(W, label, G, s, t, ref, "batch", P, 64, a.reps, grp)
                del G


SUITES = {"strong": suite_strong, "ksweep": suite_ksweep, "weak": suite_weak, "real": suite_real,
          "scale_strong": suite_scale_strong, "scale_weak": suite_scale_weak}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("suites", nargs="+", choices=list(SUITES))
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    if a.quick:
        a.seeds = min(a.seeds, 1)
    print(f"{platform.processor()} | {psutil.cpu_count(False)} núcleos / {psutil.cpu_count()} hilos | "
          f"RAM {psutil.virtual_memory().total/2**30:.0f} GB | numba {numba.__version__} "
          f"({numba.config.THREADING_LAYER}) | python {platform.python_version()}", flush=True)
    for name in a.suites:
        t0 = time.time()
        print(f"=== suite {name} ===", flush=True)
        SUITES[name](a)
        print(f"=== {name} terminado en {(time.time()-t0)/60:.1f} min ===", flush=True)


if __name__ == "__main__":
    main()
