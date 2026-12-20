"""Colocación de los textos del OCR en la cuadrícula 5x5 (sin ejecutar el OCR)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "api"))

from _ocr import colocar_en_cuadricula, limpiar  # noqa: E402


def test_limpiar():
    assert limpiar(" LÁPIZ. ") == "lápiz"
    assert limpiar("C0HETE") == "cohete"


def test_palabras_grandes_y_pequenas_invertidas():
    detecciones = []
    for i in range(25):
        fila, columna = divmod(i, 5)
        x, y = 100 + columna * 200 + (fila % 2) * 7, 80 + fila * 150
        detecciones.append({"texto": f"p{i}", "puntuacion": 0.9, "x": x, "y": y + 40, "alto": 40})
        # copia pequeña e invertida en la parte de arriba de la carta (otro texto, más pequeño)
        detecciones.append({"texto": f"inv{i}", "puntuacion": 0.95, "x": x, "y": y - 30, "alto": 22})
    assert colocar_en_cuadricula(detecciones) == [f"p{i}" for i in range(25)]


def test_casilla_sin_texto():
    detecciones = [{"texto": f"p{i}", "puntuacion": 0.9, "x": (i % 5) * 100, "y": (i // 5) * 100, "alto": 30}
                   for i in range(25) if i != 12]
    resultado = colocar_en_cuadricula(detecciones)
    assert resultado[12] == "" and resultado[13] == "p13"
