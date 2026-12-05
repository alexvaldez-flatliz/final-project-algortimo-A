"""Tablas completas de métricas HPC para escalabilidad fuerte y débil.

Por cada punto (instancia, variante, P) calcula:
  T_seq   tiempo del A* secuencial (s)
  T_P     tiempo paralelo (s)
  S       speedup               = T_seq / T_P
  E       eficiencia            = S / P
  T_o     overhead paralelo (s) = P·T_P − T_seq   (tiempo de CPU perdido en total)
  T_o/T_P overhead relativo     = fracción de P·T_P que no es trabajo útil = 1 − E
  e_KF    fracción serial de Karp-Flatt = (1/S − 1/P) / (1 − 1/P)
  N'/N    sobretrabajo          = nodos expandidos / nodos expandidos por A* secuencial
y en débil además:
  E_d     eficiencia débil      = T_1(n0) / T_P(nP)

Método: mediana de las repeticiones; métricas por semilla; media entre semillas.

Uso:  python scripts/tables.py
Salida: results/tablas_metricas.md y results/tablas_metricas.xlsx (una hoja por experimento)
"""
import os

import numpy as np
import pandas as pd

RES = os.path.join(os.path.dirname(__file__), "..", "results")
NAMES = {"seq": "A* secuencial", "adaptive": "adaptativo", "global": "OPEN global"}

GLOSARIO = [
    ("A* secuencial", "Línea base: A* clásico en 1 hilo, con un solo heap OPEN. Expande 1 nodo por iteración. "
     "T_seq se mide con él.", "1 nodo/iteración"),
    ("Batch A* m = 32", "Propuesta con lote fijo: cada ronda expande k = 32·P nodos (32 por hilo), "
     "con OPEN distribuido en P heaps. Lote chico: casi no expande de más, pero hace muchas rondas y paga más "
     "sincronización.", "k = 32·P"),
    ("Batch A* m = 64", "Igual que el anterior, con 64 nodos por hilo y ronda. Es el punto medio que se usó "
     "en las pruebas de escalabilidad (1 a 24 hilos).", "k = 64·P"),
    ("Batch A* m = 128", "Lote grande: k = 128·P. Pocas rondas y poca sincronización, pero expande más nodos "
     "innecesarios (sobretrabajo de hasta 1.6× con P = 12).", "k = 128·P"),
    ("Batch A* adaptativo", "Propuesta final. Empieza con m = 32 y ajusta m en cada ronda (entre 16 y 512) "
     "según el desperdicio observado (reaperturas y expansiones fuera de orden). Busca solo el equilibrio "
     "entre rondas y sobretrabajo.", "k = m(t)·P"),
    ("OPEN global m = 64", "Variante de control: un solo heap compartido; extraer los k mejores y actualizar "
     "OPEN es serial. Solo la expansión es paralela, así que por la ley de Amdahl no pasa de ~1×. "
     "Demuestra por qué el OPEN debe distribuirse.", "k = 64·P, OPEN serial"),
    ("random-N", "Grid N×N, 8-conectado, con 35 % de obstáculos aleatorios. Frontera ancha, mucho "
     "paralelismo.", ""),
    ("rooms-2048", "Grid 2048×2048 dividido en habitaciones de 64×64 celdas, con una puerta de 3 celdas por "
     "muro y 10 % de obstáculos sueltos; ≈ 3.7 M nodos. La heurística octil engaña porque la línea recta "
     "choca con los muros. A* expande mucho más que el largo del camino, hay más reaperturas y el lote "
     "adaptativo expande 1.1–1.2× más nodos que el secuencial.", ""),
    ("random-4096", "Grid aleatorio 4096×4096, ≈ 10.9 M nodos. Es la instancia grande de la prueba fuerte "
     "con 4 variantes.", ""),
    ("rooms-4096", "No se usó en las pruebas. La prueba fuerte con 4 variantes usa rooms-2048 y random-4096.",
     ""),
]


def _base(inst):
    return inst.split("/")[0]


def metrics(df, weak=False):
    if "group" not in df:
        df = df.assign(group=df.instance.map(_base))
    keys = ["group", "instance", "algo", "m_param", "P"]
    med = df.groupby(keys, as_index=False).median(numeric_only=True)
    med["key"] = med.group + "|" + med.instance
    ref = med[med.algo == "seq"].set_index("key")
    med["T_seq"] = med.key.map(ref.time_s)
    med["N_seq"] = med.key.map(ref.expanded)
    par = med[med.algo != "seq"].copy()
    if weak:  # el P de la referencia secuencial es el de su instancia
        par["seed"] = par.instance.str.split("/").str[1]
        t1 = par[par.P == 1].set_index(["group", "algo", "m_param", "seed"]).time_s
        par["T1_n0"] = [t1.get((g, a, m, s), np.nan) for g, a, m, s in
                        zip(par.group, par.algo, par.m_param, par.seed)]
    par["S"] = par.T_seq / par.time_s
    par["E"] = par.S / par.P
    par["T_o"] = par.P * par.time_s - par.T_seq
    par["T_o_rel"] = par.T_o / (par.P * par.time_s)
    with np.errstate(divide="ignore", invalid="ignore"):
        par["e_KF"] = np.where(par.P > 1, (1 / par.S - 1 / par.P) / (1 - 1 / par.P), np.nan)
    par["W"] = par.expanded / par.N_seq
    if weak:
        par["E_d"] = par.T1_n0 / par.time_s
    cols = ["group", "algo", "m_param", "P"]
    num = ["V", "T_seq", "time_s", "S", "E", "T_o", "T_o_rel", "e_KF", "W", "rounds"] + (["E_d"] if weak else [])
    out = par.groupby(cols, as_index=False)[num].mean()
    out["variante"] = [NAMES.get(a, f"batch m = {m}") if a != "global" else f"OPEN global m = {m}"
                       for a, m in zip(out.algo, out.m_param)]
    if weak:
        out["orden"] = out.group.str.extract(r"^(\d+)")[0].astype(int)
    else:
        out["orden"] = out.group.str.extract(r"(\d+)")[0].astype(int)
    out = out.sort_values(["orden", "group", "variante", "P"])
    return out


def to_table(d, weak=False):
    t = pd.DataFrame({
        "instancia": d.group, "variante": d.variante, "P": d.P.astype(int),
        "nodos V": d.V.round().astype(int),
        "T_seq (s)": d.T_seq.round(3), "T_P (s)": d.time_s.round(3),
        "speedup S": d.S.round(2), "eficiencia E": d.E.round(2),
        "overhead T_o (s)": d.T_o.round(3), "overhead rel. 1−E": d.T_o_rel.round(2),
        "Karp-Flatt e": d.e_KF.round(3), "sobretrabajo N'/N": d.W.round(2),
        "rondas": d.rounds.round().astype(int),
    })
    if weak:
        t.insert(8, "eficiencia débil E_d", d.E_d.round(2).values)
    return t


def md(t):
    lines = ["| " + " | ".join(t.columns) + " |", "|" + "---|" * len(t.columns)]
    for r in t.itertuples(index=False):
        cells = []
        for v in r:
            if isinstance(v, (float, np.floating)):
                cells.append("—" if np.isnan(v) else f"{v:,.3f}".rstrip("0").rstrip(".") if abs(v) < 1e3 else f"{v:,.0f}")
            elif isinstance(v, (int, np.integer)):
                cells.append(f"{v:,}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def peaks(d):
    rows = []
    for (g, v), s in d.groupby(["group", "variante"], sort=False):
        i = s.S.idxmax()
        rows.append({"instancia": g, "variante": v, "P del máximo": int(s.P[i]), "S máx": round(s.S[i], 2),
                     "E en el máximo": round(s.E[i], 2), "T_P en el máximo (s)": round(s.time_s[i], 3),
                     "T_o en el máximo (s)": round(s.T_o[i], 3),
                     "P máx probado": int(s.P.max()), "S con P máx (caída)": round(s.S[s.P.idxmax()], 2)})
    return pd.DataFrame(rows)


def main():
    exps = []
    for fname, title, weak, note in [
        ("strong.csv", "Escalabilidad fuerte — 4 variantes (rooms-2048 y random-4096, P = 1…12)", False,
         "Tamaño fijo. Compara lote fijo (m = 32, 128), adaptativo y OPEN global. 3 semillas."),
        ("scale_strong.csv", "Escalabilidad fuerte extendida — P = 1…24 (grids aleatorios 1024² a 8192²)", False,
         "Tamaño fijo y hasta 24 hilos (12 de hardware), para ver el máximo y la caída. 2 semillas."),
        ("scale_weak.csv", "Escalabilidad débil — celdas por hilo constantes (n = n0·√P)", True,
         "El problema crece con P. S es el speedup escalado (Gustafson): T_seq(n_P)/T_P(n_P). "
         "E_d = T_1(n0)/T_P(n_P). 2 semillas."),
        ("weak.csv", "Isoeficiencia — tamaños 512² a 8192² con P = 1, 2, 4, 6", False,
         "Varias tamaños fijos: muestra que E crece con el tamaño del problema. 3 semillas."),
    ]:
        path = os.path.join(RES, fname)
        if os.path.exists(path):
            d = metrics(pd.read_csv(path), weak)
            exps.append((fname.replace(".csv", ""), title, note, d, to_table(d, weak)))

    out = ["# Tablas de métricas: tiempo paralelo, speedup, eficiencia y overhead", "",
           "Generado por `scripts/tables.py` a partir de los CSV de `results/`. La misma información está en "
           "`tablas_metricas.xlsx` (una hoja por experimento).", "",
           "## Glosario de variantes e instancias", "",
           "| nombre | qué es | tamaño del lote por ronda |", "|---|---|---|"]
    out += [f"| **{a}** | {b} | {c} |" for a, b, c in GLOSARIO]
    out += ["", "## Fórmulas", "",
            "| métrica | fórmula | lectura |", "|---|---|---|",
            "| T_seq | tiempo de A* secuencial | referencia (1 hilo, mismo problema) |",
            "| T_P | tiempo con P hilos | menor es mejor |",
            "| speedup S | T_seq / T_P | ideal = P |",
            "| eficiencia E | S / P | ideal = 1 |",
            "| overhead T_o | P·T_P − T_seq | segundos de CPU perdidos (sincronización, espera, sobretrabajo); ideal = 0 |",
            "| overhead rel. | T_o / (P·T_P) = 1 − E | fracción del tiempo total de los hilos que no es trabajo útil |",
            "| Karp-Flatt e | (1/S − 1/P)/(1 − 1/P) | fracción serial experimental; si sube con P, el overhead crece con P |",
            "| sobretrabajo | N' / N | nodos expandidos por la variante / por A* secuencial; ideal = 1 |",
            "| eficiencia débil E_d | T_1(n0) / T_P(n_P) | solo en débil; ideal = 1 (tiempo constante) |",
            "",
            "Método: mediana de 3 repeticiones por punto, métricas por semilla y luego la media entre semillas. "
            "Con P = 1, S < 1 porque Batch A* paga el costo de su estructura (rondas, buzones) "
            "sin tener paralelismo.", ""]

    xl_path = os.path.join(RES, "tablas_metricas.xlsx")
    with pd.ExcelWriter(xl_path, engine="openpyxl") as xl:
        pd.DataFrame(GLOSARIO, columns=["nombre", "qué es", "lote por ronda"]).to_excel(
            xl, sheet_name="glosario", index=False)
        for name, title, note, d, t in exps:
            pk = peaks(d)
            out += [f"## {title}", "", note, "", "### Máximo por instancia y variante", ""] + md(pk) + [""]
            out += ["### Detalle por número de hilos", ""] + md(t) + [""]
            t.to_excel(xl, sheet_name=name[:31], index=False)
            pk.to_excel(xl, sheet_name=f"{name}_max"[:31], index=False)
        for ws in xl.book.worksheets:
            for col in ws.columns:
                w = max(len(str(c.value)) if c.value is not None else 0 for c in col)
                ws.column_dimensions[col[0].column_letter].width = min(max(10, w + 2), 60)
            ws.freeze_panes = "A2"

    md_path = os.path.join(RES, "tablas_metricas.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(out))
    print("guardado:", os.path.abspath(md_path), "y", os.path.abspath(xl_path))


if __name__ == "__main__":
    main()
