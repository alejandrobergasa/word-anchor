"""Lectura de la foto del tablero: OCR (RapidOCR) y colocación de las palabras en la cuadrícula 5x5.

Cada carta suele tener la palabra dos veces: grande y derecha abajo, y pequeña e invertida
arriba. Se detectan todos los textos, se usan los más grandes para estimar dónde están las
5 filas y las 5 columnas, y en cada casilla se queda el texto más grande.
"""

import re
import sys
import unicodedata
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "_vendor"))

LADO = 5
PUNTUACION_MINIMA = 0.5
_motor = None


def motor():
    global _motor
    if _motor is None:
        from rapidocr_onnxruntime import RapidOCR
        _motor = RapidOCR()
    return _motor


def limpiar(texto: str) -> str:
    """Solo letras, en minúsculas ("LÁPIZ." -> "lápiz"; "0" se lee como "o")."""
    texto = unicodedata.normalize("NFC", texto.strip().lower()).replace("0", "o")
    return re.sub(r"[^a-záéíóúüñ]", "", texto)


def _kmedias_1d(valores: np.ndarray, k: int, iteraciones: int = 30) -> np.ndarray:
    """Centros de k grupos en una dimensión (inicializados en los cuantiles)."""
    centros = np.quantile(valores, (np.arange(k) + 0.5) / k)
    for _ in range(iteraciones):
        grupo = np.abs(valores[:, None] - centros[None, :]).argmin(axis=1)
        nuevos = np.array([valores[grupo == g].mean() if np.any(grupo == g) else centros[g] for g in range(k)])
        if np.allclose(nuevos, centros):
            break
        centros = nuevos
    return np.sort(centros)


def colocar_en_cuadricula(detecciones: list[dict]) -> list[str]:
    """25 palabras (fila a fila; "" si una casilla no tiene texto)."""
    if not detecciones:
        return [""] * (LADO * LADO)
    alturas = np.array([d["alto"] for d in detecciones])
    cx = np.array([d["x"] for d in detecciones])
    cy = np.array([d["y"] for d in detecciones])

    # Las 25 detecciones más grandes marcan las filas y columnas (las palabras invertidas son pequeñas).
    grandes = np.argsort(-alturas)[: LADO * LADO]
    k = min(LADO, len(grandes))
    centros_filas = _kmedias_1d(cy[grandes], k)
    centros_columnas = _kmedias_1d(cx[grandes], k)

    casillas: list[dict | None] = [None] * (LADO * LADO)
    for d, x, y in zip(detecciones, cx, cy):
        fila = int(np.abs(centros_filas - y).argmin())
        columna = int(np.abs(centros_columnas - x).argmin())
        i = fila * LADO + columna
        if casillas[i] is None or d["alto"] * d["puntuacion"] > casillas[i]["alto"] * casillas[i]["puntuacion"]:
            casillas[i] = d
    return [c["texto"] if c else "" for c in casillas]


def leer_tablero(imagen: bytes) -> dict:
    resultado, _ = motor()(imagen)
    detecciones = []
    for caja, texto, puntuacion in resultado or []:
        palabra = limpiar(texto)
        puntuacion = float(puntuacion)
        if len(palabra) < 2 or puntuacion < PUNTUACION_MINIMA:
            continue
        caja = np.array(caja, dtype=float)
        detecciones.append({
            "texto": palabra,
            "original": texto,
            "puntuacion": round(puntuacion, 3),
            "x": float(caja[:, 0].mean()),
            "y": float(caja[:, 1].mean()),
            "alto": float(np.linalg.norm(caja[3] - caja[0])),
        })
    return {"palabras": colocar_en_cuadricula(detecciones), "detecciones": detecciones}
