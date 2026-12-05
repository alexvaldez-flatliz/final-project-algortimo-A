# Batch A* paralelo en memoria compartida (Grupo 3 — AHPC)

Paralelización de A* mediante expansión por lotes con multithreading.
Python + **Numba** (`@njit(parallel=True)`, backend OpenMP): el código se compila
a nativo y los hilos se ejecutan sin GIL, sobre memoria compartida.

## Estructura

```
pastar/
  graph.py      grafos CSR, grids (random, rooms, Moving AI .map), redes viales, heurísticas
  heap.py       heap binario indexado (decrease-key) por partición
  astar.py      kernels: A* secuencial, Batch A* (OPEN distribuida + lote adaptativo),
                Batch A* con OPEN global (fiel al PRAM, para mostrar Amdahl)
  solver.py     interfaz Python, workspaces, métricas (fases, ociosidad, memoria)
  instances.py  catálogo de instancias reproducibles por semilla
  timing.py     contador de ciclos TSC usable dentro de Numba
scripts/
  download_data.py      Moving AI "street" + red vial de Lima (OpenStreetMap, osmnx)
  validate.py           optimalidad: las 3 variantes == A* secuencial (cientos de instancias)
  validate_movingai.py  optimalidad contra los costos publicados por Moving AI (30 ciudades)
  quick_bench.py        speedup de una instancia para varios P y m
  bench.py              suites strong / ksweep / weak / real  -> results/*.csv
  plot.py               figuras results/fig_*.png y tabla results/summary.md
```

## Algoritmos

| Variante | OPEN | Selección del lote | Fase 4 | Uso |
|---|---|---|---|---|
| `seq` | 1 heap | 1 nodo | serial | T1, referencia de optimalidad |
| `batch` | P heaps (dueño = hash(v >> 3) mod P) | top-m de cada partición (k = m·P) | paralela | propuesta principal |
| `adaptive` | ídem | m se ajusta cada ronda según la tasa de reaperturas | paralela | propuesta sin calibrar m por instancia |
| `global` | 1 heap | top-k exacto (ExtraerMinK serial) | serial | fiel al PRAM del informe parcial: muestra el límite de Amdahl |

## Decisiones de diseño (respecto al informe parcial)

| Informe parcial | Implementación | Motivo |
|---|---|---|
| k = p | k = m·P, con m fijo o adaptativo | Con k = p el trabajo por ronda (~µs) es menor que el costo de sincronizar (~2 µs por región paralela en un Ryzen 5 3600). |
| OPEN única | OPEN repartida en P heaps indexados | Con un heap global, las fases 1 y 4 son seriales y el speedup queda en ~1 (se mide con la variante `global`). |
| OrdenarPorDestino + MínimoPorG | Buzones ob[hilo, dueño]; el dueño reduce al mínimo en O(n) | Es la misma semántica sin ordenar y sin locks ni atómicos. |
| Tiempo de contención (locks) | Tiempo ocioso = P·T_pared − Σ trabajo útil (TSC por hilo y fase) | El diseño no usa locks. La pérdida está en las barreras y el desbalance. |

La optimalidad se garantiza con la parada `g[t] ≤ min f(OPEN)` y la reapertura de nodos.

## Datos

* **Grids sintéticos** con semilla: `random-N` (35 % de obstáculos) y `rooms-N` (habitaciones de 64 con puertas).
* **Moving AI Lab — street**: 90 mapas rasterizados de ciudades reales con consultas y costos óptimos publicados.
* **OpenStreetMap — Lima Metropolitana + Callao** (red para autos, © colaboradores de OSM, ODbL); heurística haversine.

Google Maps no se usa: su API entrega rutas, no el grafo vial, y sus términos prohíben extraer o almacenar los datos para ruteo propio.

## Resultados principales

Informe completo en [docs/informe_final.md](docs/informe_final.md); figuras en `results/`.

* Hasta **3.5×** sobre A* secuencial (grid 4096², P = 12) y **3.66×** con P = 6 en un grid de 43.6 M nodos, siempre con costo óptimo.
* OPEN global (fiel al PRAM original): ≤ 1× → límite de Amdahl.
* k = p (informe parcial): 0.2× por granularidad; el mejor lote es k ≈ N/L (paralelismo del camino crítico).
* Isoeficiencia: con P = 6, la eficiencia sube de 0.20 a 0.61 al crecer el grid de 512² a 8192².

## Uso

```
pip install -r requirements.txt
python scripts/download_data.py            # datos reales
python scripts/validate.py                 # optimalidad vs A* secuencial
python scripts/validate_movingai.py        # optimalidad vs óptimos publicados
python scripts/bench.py strong ksweep weak real
python scripts/plot.py
```
