"""Catálogo de instancias de prueba (reproducibles por semilla).

  random-<N>   grid N×N con 35 % de obstáculos uniformes
  rooms-<N>    grid N×N de habitaciones de 64 celdas con una puerta por muro
  street-<i>   mapa "street" 1024×1024 de Moving AI Lab (ciudad real), consulta más difícil
  lima         red vial de Lima Metropolitana + Callao (OpenStreetMap)
"""
import glob
import math
import os

import numpy as np

from .graph import (grid_graph, random_grid, rooms_grid, load_movingai_map, load_movingai_scen,
                    far_endpoints, road_graph)

DATA = os.path.join(os.path.dirname(__file__), "..", "data")


def street_maps(size=1024):
    return sorted(glob.glob(os.path.join(DATA, "movingai", "street", f"*_{size}.map")))


def load_lima():
    path = os.path.join(DATA, "osm", "lima_drive.npz")
    if not os.path.exists(path):
        raise FileNotFoundError("falta data/osm/lima_drive.npz: ejecuta scripts/download_data.py")
    d = np.load(path)
    return road_graph(d["lon"], d["lat"], d["u"], d["v"], d["length"], "lima")


def _far_pair(G, seed, samples=400):
    """Par (s, t) aleatorio pero largo: el más distante de `samples` pares al azar."""
    rng = np.random.default_rng(seed)
    a = rng.integers(0, G.n_nodes, samples)
    b = rng.integers(0, G.n_nodes, samples)
    lat1, lat2, dlon = G.ys[a], G.ys[b], G.xs[b] - G.xs[a]
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    i = int(np.argmax(h))
    return int(a[i]), int(b[i])


def build(name: str, seed: int = 0):
    """Devuelve (G, s, t, etiqueta)."""
    kind, _, arg = name.partition("-")
    if kind == "random":
        n = int(arg)
        G = grid_graph(random_grid(n, n, 0.35, seed), name)
        s, t = far_endpoints(G)
    elif kind == "rooms":
        n = int(arg)
        G = grid_graph(rooms_grid(n, n, 64, 0.1, seed), name)
        s, t = far_endpoints(G)
    elif kind == "street":
        maps = street_maps(1024)
        path = maps[(int(arg) + seed) % len(maps)]
        G = grid_graph(load_movingai_map(path), os.path.basename(path)[:-4])
        sx, sy, gx, gy, _ = load_movingai_scen(path + ".scen")[-1]
        s, t = G.node_of_cell(sy, sx), G.node_of_cell(gy, gx)
    elif kind == "lima":
        G = load_lima()
        s, t = _far_pair(G, seed)
    else:
        raise ValueError(name)
    return G, s, t, f"{name}/s{seed}"
