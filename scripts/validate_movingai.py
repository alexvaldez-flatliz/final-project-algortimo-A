"""Valida A* secuencial y Batch A* contra los costos óptimos publicados por Moving AI Lab.

Uso:  python scripts/validate_movingai.py [--size 1024] [--per-map 10] [--P 6] [--m 64]
Toma las consultas de los buckets más difíciles (más largas) de cada mapa.
"""
import argparse
import glob
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pastar import grid_graph, load_movingai_map, load_movingai_scen, solve_seq, solve_batch, BatchWorkspace  # noqa: E402

DATA = os.path.join(os.path.dirname(__file__), "..", "data", "movingai", "street")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--per-map", type=int, default=10)
    ap.add_argument("--P", type=int, default=6)
    ap.add_argument("--m", type=int, default=64)
    a = ap.parse_args()
    maps = sorted(glob.glob(os.path.join(DATA, f"*_{a.size}.map")))
    if not maps:
        sys.exit("No hay mapas: ejecuta scripts/download_data.py")
    checks = fails = 0
    for mp in maps:
        G = grid_graph(load_movingai_map(mp), os.path.basename(mp))
        ws = BatchWorkspace(G, a.P, a.m)
        scen = load_movingai_scen(mp + ".scen")[-a.per_map:]
        for sx, sy, gx, gy, opt in scen:
            s, t = G.node_of_cell(sy, sx), G.node_of_cell(gy, gx)
            r1 = solve_seq(G, s, t)
            r2 = solve_batch(G, s, t, a.P, a.m, ws=ws)
            for r in (r1, r2):
                checks += 1
                if abs(r.cost - opt) > 1e-5 * max(1.0, opt):
                    fails += 1
                    print(f"FALLO {G.name} {r.algo}: {r.cost} != {opt}")
        print(f"{G.name:22s} V={G.n_nodes:>9,}  ok ({len(scen)} consultas, última opt={opt:.2f})")
    print(f"{checks} comprobaciones contra óptimos publicados, {fails} fallos")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
