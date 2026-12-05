"""Descarga los datos de prueba.

  * Moving AI Lab, set "street": 90 mapas de ciudades reales (256/512/1024) con
    escenarios y costos óptimos publicados.  https://movingai.com/benchmarks/street/
  * OpenStreetMap: red vial (network_type="drive") de Lima Metropolitana + Callao
    vía osmnx/Overpass. Se guarda como arrays (lon, lat, u, v, longitud_m) en .npz.
    Datos © colaboradores de OpenStreetMap, licencia ODbL.

Uso:  python scripts/download_data.py [--skip-movingai] [--skip-osm]
"""
import argparse
import io
import os
import urllib.request
import zipfile

import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..", "data")
MOVINGAI = "https://movingai.com/benchmarks/street/"
# (oeste, sur, este, norte) — Lima Metropolitana y Callao
LIMA_BBOX = (-77.20, -12.30, -76.80, -11.80)


def download_movingai():
    out = os.path.join(ROOT, "movingai", "street")
    os.makedirs(out, exist_ok=True)
    for name in ("street-map.zip", "street-scen.zip"):
        print("descargando", name)
        with urllib.request.urlopen(MOVINGAI + name) as resp:
            zipfile.ZipFile(io.BytesIO(resp.read())).extractall(out)


def download_osm(bbox=LIMA_BBOX, name="lima_drive"):
    import osmnx as ox
    out = os.path.join(ROOT, "osm")
    os.makedirs(out, exist_ok=True)
    print("descargando red vial OSM", bbox, "(puede tardar varios minutos)")
    G = ox.graph_from_bbox(bbox, network_type="drive", simplify=True)
    G = ox.truncate.largest_component(G, strongly=True)
    nodes = list(G.nodes)
    idx = {n: i for i, n in enumerate(nodes)}
    lon = np.array([G.nodes[n]["x"] for n in nodes])
    lat = np.array([G.nodes[n]["y"] for n in nodes])
    best = {}
    for u, v, d in G.edges(data=True):
        key = (idx[u], idx[v])
        best[key] = min(best.get(key, np.inf), float(d["length"]))
    uv = np.array(list(best.keys()), dtype=np.int64)
    np.savez_compressed(os.path.join(out, name + ".npz"), lon=lon, lat=lat,
                        u=uv[:, 0], v=uv[:, 1], length=np.array(list(best.values())))
    print(f"{name}: {len(nodes):,} nodos, {len(best):,} aristas")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-movingai", action="store_true")
    ap.add_argument("--skip-osm", action="store_true")
    a = ap.parse_args()
    if not a.skip_movingai:
        download_movingai()
    if not a.skip_osm:
        download_osm()
