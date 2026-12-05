"""Convierte las animaciones en secuencias de fotogramas estáticos (para PDF/impresión).

Cada GIF -> 2 imágenes de 3 fotogramas apilados (a-c, d-f), con el encabezado y la
leyenda del GIF una sola vez y una etiqueta por fotograma.

Uso:  python scripts/gif_secuencias.py
Salida: results/secuencia_ruta_1.png, _2.png, results/secuencia_detalle_1.png, _2.png
"""
import os

from PIL import Image, ImageDraw, ImageFont

RES = os.path.join(os.path.dirname(__file__), "..", "results")
FONT = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", 26)
T_SEQ_MS = 234.6   # A* secuencial en Milán (mediana medida, ver visualize.py)
T_BAT_MS = 112.9   # Batch A* 6 hilos


def frame(gif, k):
    gif.seek(k)
    return gif.convert("RGB")


def build(name, frames, labels, top, bottom, prefix):
    gif = Image.open(os.path.join(RES, name))
    W, H = gif.size
    first = frame(gif, frames[0])
    header = first.crop((0, 0, W, top))
    legend = first.crop((0, bottom, W, H))
    band = 40
    for part in range(2):
        ks, ls = frames[3 * part:3 * part + 3], labels[3 * part:3 * part + 3]
        body_h = bottom - top
        out = Image.new("RGB", (W, header.height + 3 * (band + body_h) + legend.height), "white")
        out.paste(header, (0, 0))
        y = header.height
        draw = ImageDraw.Draw(out)
        for k, lab in zip(ks, ls):
            draw.rectangle((0, y, W, y + band - 4), fill="#eef4fc")
            draw.text((14, y + 4), lab, font=FONT, fill="#0e3d7e")
            out.paste(frame(gif, k).crop((0, top, W, bottom)), (0, y + band))
            y += band + body_h
        out.paste(legend, (0, y))
        path = os.path.join(RES, f"{prefix}_{part + 1}.png")
        out.save(path, optimize=True)
        print("guardado:", os.path.abspath(path), out.size)


def main():
    # anim_ruta.gif: 90 cuadros, el cuadro i corresponde a t = i/89 * T_seq
    fr = [10, 25, 43, 55, 70, 89]
    lab = []
    for c, k in zip("abcdef", fr):
        t = k / 89 * T_SEQ_MS
        extra = ""
        if abs(t - T_BAT_MS) < 3:
            extra = "  — Batch A* ya terminó; A* secuencial sigue buscando"
        elif k == 89:
            extra = "  — termina A* secuencial (2.08× más lento)"
        lab.append(f"({c})  t ≈ {t:.0f} ms{extra}")
    build("anim_ruta.gif", fr, lab, top=58, bottom=545, prefix="secuencia_ruta")

    # anim_detalle_comparacion.gif: el cuadro k = iteración k+1 de A* secuencial
    # y ronda min(k+1, 43) de Batch A*
    fr = [4, 14, 29, 42, 120, 248]
    lab = []
    for c, k in zip("abcdef", fr):
        it, rd = k + 1, min(k + 1, 43)
        extra = "  — Batch A* terminó" if rd == 43 and it == 43 else (
            "  — A* secuencial terminó" if it == 249 else "")
        lab.append(f"({c})  A* secuencial: iteración {it}/249   ·   Batch A*: ronda {rd}/43{extra}")
    build("anim_detalle_comparacion.gif", fr, lab, top=67, bottom=420, prefix="secuencia_detalle")


if __name__ == "__main__":
    main()
