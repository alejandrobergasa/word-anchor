"""Descarga, caché en disco y consulta de ConceptNet Numberbatch en español.

Numberbatch (https://github.com/commonsense/conceptnet-numberbatch) son embeddings que
combinan conocimiento de sentido común (ConceptNet) con embeddings estadísticos. Captura
relaciones de asociación (p. ej. "rey" con "corona") que fastText, entrenado solo con
texto, a veces no ve, por lo que se usa junto a fastText.

El archivo completo pesa ~3 GB y está ordenado por idioma. La primera vez se lee en
streaming, se guardan solo las palabras sueltas en español y se corta la descarga al
terminar ese bloque. Las siguientes ejecuciones leen el caché local.
"""

import gzip
import os
import re
import urllib.request
from pathlib import Path

import numpy as np

from embeddings import avisar
from texto import normalizar

URL_MODELO = "https://conceptnet.s3.amazonaws.com/downloads/2019/numberbatch/numberbatch-19.08.txt.gz"
PREFIJO_ESPANOL = "/c/es/"

NOMBRE_ARCHIVO_PALABRAS = "numberbatch.es.palabras.txt"
NOMBRE_ARCHIVO_VECTORES = "numberbatch.es.vectores.npy"

# Solo palabras sueltas con letras del español (se descartan expresiones, símbolos y números).
PATRON_SOLO_LETRAS = re.compile(r"^[a-záéíóúüñ]+$")


def descargar_y_cachear(directorio: Path) -> None:
    """Lee el bloque en español de Numberbatch y lo guarda en disco."""
    directorio.mkdir(parents=True, exist_ok=True)
    avisar("Descargando ConceptNet Numberbatch en español (solo la primera vez; ~1 GB, unos minutos)...")

    peticion = urllib.request.Request(URL_MODELO, headers={"User-Agent": "puente/1.0"})
    respuesta = urllib.request.urlopen(peticion, timeout=60)
    archivo = gzip.open(respuesta, mode="rt", encoding="utf-8")
    archivo.readline()  # cabecera "numero_de_palabras dimensiones"

    palabras: list[str] = []
    vectores: list[np.ndarray] = []
    bloque_espanol_visto = False

    for numero_de_linea, linea in enumerate(archivo, start=1):
        if numero_de_linea % 1_000_000 == 0:
            avisar(f"  {numero_de_linea:,} líneas leídas")

        if not linea.startswith(PREFIJO_ESPANOL):
            if bloque_espanol_visto:
                break  # el archivo está ordenado por idioma: ya no habrá más palabras en español
            continue

        bloque_espanol_visto = True
        termino, _, valores = linea.partition(" ")
        palabra = termino[len(PREFIJO_ESPANOL):]
        if PATRON_SOLO_LETRAS.match(palabra):
            palabras.append(palabra)
            vectores.append(np.array(valores.split(), dtype=np.float16))
    respuesta.close()

    if not palabras:
        raise RuntimeError("No se encontraron palabras en español en el archivo de Numberbatch.")

    # Archivos temporales y renombrado al final, para no dejar nunca un caché a medias.
    ruta_palabras = directorio / NOMBRE_ARCHIVO_PALABRAS
    ruta_vectores = directorio / NOMBRE_ARCHIVO_VECTORES
    temporal_palabras = ruta_palabras.with_suffix(".tmp")
    temporal_vectores = ruta_vectores.with_suffix(".tmp")

    temporal_palabras.write_text("\n".join(palabras), encoding="utf-8")
    with open(temporal_vectores, "wb") as destino:
        np.save(destino, np.stack(vectores))
    os.replace(temporal_palabras, ruta_palabras)
    os.replace(temporal_vectores, ruta_vectores)
    avisar(f"Numberbatch guardado en {directorio} ({len(palabras):,} palabras)")


class Numberbatch:
    """Palabras en español con sus vectores de Numberbatch."""

    def __init__(self, directorio: Path, rehacer_cache: bool = False):
        ruta_palabras = directorio / NOMBRE_ARCHIVO_PALABRAS
        ruta_vectores = directorio / NOMBRE_ARCHIVO_VECTORES
        if rehacer_cache or not (ruta_palabras.exists() and ruta_vectores.exists()):
            descargar_y_cachear(directorio)

        palabras = ruta_palabras.read_text(encoding="utf-8").split("\n")
        self._vectores = np.load(ruta_vectores, mmap_mode="r")

        self._posicion_exacta: dict[str, int] = {}
        self._posicion_sin_tildes: dict[str, int] = {}
        for posicion, palabra in enumerate(palabras):
            self._posicion_exacta.setdefault(palabra, posicion)
            self._posicion_sin_tildes.setdefault(normalizar(palabra), posicion)

    def posicion(self, palabra: str) -> int | None:
        """Posición de la palabra (con tildes si coincide; si no, ignorándolas), o None."""
        en_minusculas = palabra.strip().lower()
        if en_minusculas in self._posicion_exacta:
            return self._posicion_exacta[en_minusculas]
        return self._posicion_sin_tildes.get(normalizar(palabra))

    def vectores_unitarios(self, posiciones: list[int]) -> np.ndarray:
        """Vectores de las posiciones indicadas, normalizados a longitud 1."""
        vectores = np.asarray(self._vectores[posiciones], dtype=np.float32)
        longitudes = np.linalg.norm(vectores, axis=1, keepdims=True)
        return vectores / np.maximum(longitudes, 1e-8)
