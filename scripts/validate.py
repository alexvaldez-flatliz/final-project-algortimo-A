"""Validación de optimalidad: Batch A* debe dar el mismo costo que A* secuencial.

Uso:  python scripts/validate.py [--trials 40]
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pastar import (grid_graph, random_grid, rooms_grid, far_endpoints,  # noqa: E402
                    solve_seq, solve_batch, solve_global)


def path_cost(G, path):
    c = 0.0
    for a, b in zip(path[:-1], path[1:]):
        lo, hi = G.indptr[a], G.indptr[a + 1]
        idx = np.nonzero(G.indices[lo:hi] == b)[0]
        assert idx.size, f"arista inexistente {a}->{b}"
        c += G.weights[lo + idx[0]]
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=40)
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    configs = [(1, 1), (1, 16), (2, 4), (3, 7), (4, 32), (6, 64), (12, 8)]
    fails = 0
    checks = 0
    for trial in range(args.trials):
        H, W = rng.integers(8, 120, size=2)
        if trial % 2:
            free = random_grid(H, W, rng.uniform(0.0, 0.4), seed=trial)
        else:
            free = rooms_grid(H, W, int(rng.integers(5, 20)), rng.uniform(0.0, 0.2), seed=trial)
        G = grid_graph(free)
        if G.n_nodes < 2:
            continue
        s, t = far_endpoints(G)
        if trial % 3 == 0:  # también pares aleatorios (incluye casos sin camino)
            s, t = (int(x) for x in rng.integers(0, G.n_nodes, size=2))
        ref = solve_seq(G, s, t)
        runs = [(f"batch P={P} m={m}", lambda P=P, m=m: solve_batch(G, s, t, P, m)) for P, m in configs]
        runs += [(f"global P={P} m={m}", lambda P=P, m=m: solve_global(G, s, t, P, m)) for P, m in configs[::2]]
        runs += [(f"adaptive P={P}", lambda P=P: solve_batch(G, s, t, P, 8, adapt=True, m_min=2, m_max=64))
                 for P in (1, 4, 6)]
        for label, run in runs:
            r = run()
            checks += 1
            ok = (np.isinf(ref.cost) and np.isinf(r.cost)) or abs(ref.cost - r.cost) <= 1e-9 * max(1, ref.cost)
            if ok and np.isfinite(r.cost):
                p = r.path(s, t)
                ok = p[0] == s and p[-1] == t and abs(path_cost(G, p) - r.cost) <= 1e-6
            if not ok:
                fails += 1
                print(f"FALLO trial={trial} {H}x{W} {label}: seq={ref.cost} obtenido={r.cost}")
    print(f"{checks} comprobaciones, {fails} fallos")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
