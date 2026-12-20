"""Descarga, caché en disco y consulta de los embeddings fastText en español.

Se usa el modelo preentrenado `cc.es.300` de fastText (300 dimensiones). El
archivo original pesa ~1,3 GB comprimido y sus palabras están ordenadas de más
a menos frecuente. Como solo necesitamos las palabras frecuentes, la primera
vez se lee el archivo en streaming, se guardan únicamente las primeras N filas
en un formato compacto (`.npy` + lista de palabras) y se corta la descarga.
Las siguientes ejecuciones leen ese caché local, que es casi instantáneo.
"""

import gzip
import os
import sys
import urllib.request
from pathlib import Path

import numpy as np

from texto import normalizar

URL_MODELO = "https://dl.fbaipublicfiles.com/fasttext/vectors-crawl/cc.es.300.vec.gz"
DIMENSIONES = 300
FILAS_POR_DEFECTO = 1_000_000

NOMBRE_ARCHIVO_PALABRAS = "cc.es.300.palabras.txt"
NOMBRE_ARCHIVO_VECTORES = "cc.es.300.vectores.npy"


def directorio_cache_por_defecto() -> Path:
    """Carpeta del caché: variable de entorno PUENTE_CACHE o ~/.cache/puente."""
    carpeta_indicada = os.environ.get("PUENTE_CACHE")
    if carpeta_indicada:
        return Path(carpeta_indicada)
    return Path.home() / ".cache" / "puente"


def avisar(mensaje: str) -> None:
    """Los avisos de progreso van a stderr para no mezclarse con los resultados."""
    print(mensaje, file=sys.stderr, flush=True)


def descargar_y_cachear(directorio: Path, filas: int) -> None:
    """Lee las primeras `filas` palabras del modelo fastText y las guarda en disco."""
    directorio.mkdir(parents=True, exist_ok=True)
    avisar(f"Descargando las {filas:,} palabras más frecuentes de fastText (solo la primera vez)...")

    peticion = urllib.request.Request(URL_MODELO, headers={"User-Agent": "puente/1.0"})
    respuesta = urllib.request.urlopen(peticion, timeout=60)
    archivo_vec = gzip.GzipFile(fileobj=respuesta)
    archivo_vec.readline()  # la primera línea es la cabecera "numero_de_palabras dimensiones"

    palabras: list[str] = []
    vectores = np.empty((filas, DIMENSIONES), dtype=np.float16)

    for linea in archivo_vec:
        campos = linea.split()
        palabra = campos[0].decode("utf-8", errors="replace")
        valores = campos[1:]
        if len(valores) != DIMENSIONES:
            continue  # línea mal formada; se ignora

        vectores[len(palabras)] = np.array(valores, dtype=np.float32)
        palabras.append(palabra)

        if len(palabras) % 50_000 == 0:
            avisar(f"  {len(palabras):,} / {filas:,} palabras leídas")
        if len(palabras) == filas:
            break
    respuesta.close()

    vectores = vectores[: len(palabras)]

    # Se escribe en archivos temporales y se renombra al final, para que una
    # descarga interrumpida nunca deje un caché a medias.
    ruta_palabras = directorio / NOMBRE_ARCHIVO_PALABRAS
    ruta_vectores = directorio / NOMBRE_ARCHIVO_VECTORES
    temporal_palabras = ruta_palabras.with_suffix(".tmp")
    temporal_vectores = ruta_vectores.with_suffix(".tmp")

    temporal_palabras.write_text("\n".join(palabras), encoding="utf-8")
    with open(temporal_vectores, "wb") as destino:
        np.save(destino, vectores)
    os.replace(temporal_palabras, ruta_palabras)
    os.replace(temporal_vectores, ruta_vectores)
    avisar(f"Caché guardado en {directorio}")


class Embeddings:
    """Palabras en español (ordenadas por frecuencia) con sus vectores fastText."""

    def __init__(self, directorio: Path | None = None, filas: int = FILAS_POR_DEFECTO,
                 rehacer_cache: bool = False):
        self.directorio = directorio or directorio_cache_por_defecto()
        ruta_palabras = self.directorio / NOMBRE_ARCHIVO_PALABRAS
        ruta_vectores = self.directorio / NOMBRE_ARCHIVO_VECTORES

        if not rehacer_cache and ruta_palabras.exists() and ruta_vectores.exists():
            # Un caché guardado con menos filas de las pedidas se vuelve a descargar.
            filas_guardadas = ruta_palabras.read_text(encoding="utf-8").count("\n") + 1
            rehacer_cache = filas_guardadas < filas
        if rehacer_cache or not (ruta_palabras.exists() and ruta_vectores.exists()):
            descargar_y_cachear(self.directorio, filas)

        self.palabras: list[str] = ruta_palabras.read_text(encoding="utf-8").split("\n")
        # mmap_mode="r": el archivo no se carga entero en memoria, solo las filas que se piden.
        self._vectores = np.load(ruta_vectores, mmap_mode="r")
        self._construir_indices()

    def _construir_indices(self) -> None:
        # Posición de cada palabra tal cual aparece (distingue "Luna" de "luna").
        # Si una palabra se repite, se conserva la primera, que es la más frecuente.
        self._posicion_exacta: dict[str, int] = {}
        # Posición de cada palabra en minúsculas por su forma sin tildes, para que
        # "lapiz" encuentre "lápiz". Las palabras más frecuentes tienen prioridad.
        self._posicion_sin_tildes: dict[str, int] = {}

        for posicion, palabra in enumerate(self.palabras):
            self._posicion_exacta.setdefault(palabra, posicion)
            if palabra == palabra.lower():
                self._posicion_sin_tildes.setdefault(normalizar(palabra), posicion)

    def posicion(self, palabra: str) -> int | None:
        """Posición de la palabra en el modelo (o None si no existe).

        Primero se busca la palabra tal cual (en minúsculas); si no está, se
        busca ignorando tildes.
        """
        en_minusculas = palabra.strip().lower()
        if en_minusculas in self._posicion_exacta:
            return self._posicion_exacta[en_minusculas]
        return self._posicion_sin_tildes.get(normalizar(palabra))

    def posicion_exacta(self, palabra: str) -> int | None:
        """Posición de la palabra respetando mayúsculas y tildes (None si no existe)."""
        return self._posicion_exacta.get(palabra)

    def posicion_mas_frecuente_sin_tildes(self, palabra: str) -> int | None:
        """Posición de la variante en minúsculas más frecuente con las mismas letras sin tildes.

        Para "cancion" devuelve la posición de "canción" si es más frecuente.
        """
        return self._posicion_sin_tildes.get(normalizar(palabra))

    def vectores_unitarios(self, posiciones: list[int]) -> np.ndarray:
        """Vectores de las posiciones indicadas, normalizados a longitud 1.

        Con vectores unitarios, el producto escalar es directamente la
        similitud coseno.
        """
        vectores = np.asarray(self._vectores[posiciones], dtype=np.float32)
        longitudes = np.linalg.norm(vectores, axis=1, keepdims=True)
        return vectores / np.maximum(longitudes, 1e-8)
