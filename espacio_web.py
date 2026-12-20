"""Lee el archivo de vectores de la web (web/datos/vectores.bin) desde Python.

Ofrece la misma interfaz que `EspacioSemantico` que usan buscador, planificador y
verificación (`palabras`, `vectores_candidatas`, `dimensiones`, `conoce`, `vectores_de`),
pero con los vectores cuantizados que usa el navegador. Sirve para el test del port a
JavaScript: con los mismos vectores, Python y JavaScript deben dar exactamente lo mismo.
"""

import json
import struct
from pathlib import Path

import numpy as np

from texto import normalizar

FLAG_CANDIDATA = 1
FLAG_PRINCIPAL_SIN_TILDES = 2


class EspacioWeb:
    def __init__(self, ruta: Path):
        datos = Path(ruta).read_bytes()
        if datos[:4] != b"WAV1":
            raise ValueError(f"{ruta} no es un archivo de vectores de la web.")
        longitud = struct.unpack("<I", datos[4:8])[0]
        cabecera = json.loads(datos[8:8 + longitud].decode("utf-8"))
        inicio = 8 + longitud
        inicio += (-inicio) % 4
        n, d = cabecera["n"], cabecera["dimensiones"]
        escalas = np.frombuffer(datos, dtype="<f4", count=n, offset=inicio)
        enteros = np.frombuffer(datos, dtype=np.int8, count=n * d, offset=inicio + 4 * n).reshape(n, d)

        self.cabecera = cabecera
        self.dimensiones = d
        self.todas = cabecera["palabras"]
        self.flags = cabecera["flags"]
        self.vectores = (enteros.astype(np.float32) * escalas[:, None]).astype(np.float32)
        filas = [i for i, f in enumerate(self.flags) if f & FLAG_CANDIDATA]
        self.palabras = [self.todas[i] for i in filas]
        self.vectores_candidatas = self.vectores[filas]

        self._exacta: dict[str, int] = {}
        self._sin_tildes: dict[str, int] = {}
        for i, palabra in enumerate(self.todas):
            self._exacta.setdefault(palabra, i)
            if self.flags[i] & FLAG_PRINCIPAL_SIN_TILDES:
                self._sin_tildes.setdefault(normalizar(palabra), i)
        for i, palabra in enumerate(self.todas):
            self._sin_tildes.setdefault(normalizar(palabra), i)

    def posicion(self, palabra: str) -> int | None:
        minusculas = palabra.strip().lower()
        if minusculas in self._exacta:
            return self._exacta[minusculas]
        return self._sin_tildes.get(normalizar(palabra))

    def conoce(self, palabra: str) -> bool:
        return self.posicion(palabra) is not None

    def vectores_de(self, palabras: list[str]) -> np.ndarray:
        return self.vectores[[self.posicion(p) for p in palabras]]
