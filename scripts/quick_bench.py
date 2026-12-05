"""Benchmark rápido de una instancia: A* secuencial vs Batch A* para varios P y m.

Uso:  python scripts/quick_bench.py --kind rooms --size 2048 --m 64
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pastar import (grid_graph, random_grid, rooms_grid, far_endpoints,  # noqa: E402
                    solve_seq, solve_batch, BatchWorkspace)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="rooms", choices=["rooms", "random"])
    ap.add_argument("--size", type=int, default=2048)
    ap.add_argument("--density", type=float, default=0.1)
    ap.add_argument("--room", type=int, default=64)
    ap.add_argument("--m", type=int, nargs="+", default=[64])
    ap.add_argument("--P", type=int, nargs="+", default=[1, 2, 4, 6, 8, 12])
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()

    t0 = time.perf_counter()
    if a.kind == "rooms":
        free = rooms_grid(a.size, a.size, a.room, a.density, a.seed)
    else:
        free = random_grid(a.size, a.size, a.density, a.seed)
    G = grid_graph(free)
    s, t = far_endpoints(G)
    print(f"{a.kind} {a.size}x{a.size}: V={G.n_nodes:,} E={G.n_edges:,} "
          f"({G.nbytes/2**20:.0f} MiB)  construido en {time.perf_counter()-t0:.1f}s")

    solve_seq(G, s, t)  # warm-up / compilación
    seq = min((solve_seq(G, s, t) for _ in range(a.reps)), key=lambda r: r.time_s)
    print(f"seq   cost={seq.cost:.3f} exp={seq.expanded:,} T={seq.time_s*1e3:.1f} ms "
          f"(search {seq.search_s*1e3:.1f} ms)")

    for m in a.m:
        base = None
        for P in a.P:
            ws = BatchWorkspace(G, P, m)
            solve_batch(G, s, t, P, m, ws=ws)
            r = min((solve_batch(G, s, t, P, m, ws=ws) for _ in range(a.reps)), key=lambda r: r.time_s)
            assert abs(r.cost - seq.cost) < 1e-6 * seq.cost, (r.cost, seq.cost)
            base = base or r.time_s
            ph = r.phase_s
            idle = (ph["A"] + ph["B"]) * P - (r.busy_s["A"] + r.busy_s["B"])
            print(f"m={m:4d} P={P:2d} k={m*P:5d} T={r.time_s*1e3:8.1f} ms  "
                  f"S_abs={seq.time_s/r.time_s:5.2f} S_rel={base/r.time_s:5.2f} E_rel={base/r.time_s/P:4.2f}  "
                  f"exp={r.expanded:,} (x{r.expanded/seq.expanded:.3f}) reop={r.reopened:,} rounds={r.rounds:,}  "
                  f"serial={ph['serial']*1e3:.1f} A={ph['A']*1e3:.1f} B={ph['B']*1e3:.1f} "
                  f"idle={idle/(P*(ph['A']+ph['B']) or 1)*100:4.1f}% imb={r.imbalance:.2f}")


if __name__ == "__main__":
    main()
