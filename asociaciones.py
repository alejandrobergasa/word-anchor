"""Asociaciones de palabras como complemento de la similitud de los vectores.

Los vectores de fastText miden "aparecen en contextos parecidos", pero no conocen
asociaciones culturales como oso -> miel. Aquí se añaden dos fuentes que sí:

  1. Normas de asociación libre de personas (Small World of Words, SWOW-RP):
     fuerza = raíz cuadrada de la proporción de respuestas, en cualquier dirección
     (si "oso" evoca "miel" o si "miel" evoca "oso"). Es opcional y hay que
     descargar el archivo a mano (ver README).
  2. Un modelo de lenguaje (DeepSeek) al que se pregunta qué palabras asocia con
     cada palabra de entrada: fuerza = 1 / (1 + (posición - 1) / 5), de modo que
     la 1.ª vale 1, la 6.ª 0,5 y la 21.ª 0,2.
  3. Puentes del mismo modelo de lenguaje: para cada pareja de objetivos se le pide
     las palabras que conectan a las dos (luna + oso -> amor, miel...). Un puente
     recibe el bono con AMBOS objetivos de su pareja, con la misma fuerza por posición.

Cada fuente se multiplica por su peso y el resultado se SUMA a la similitud coseno
entre la candidata y cada palabra de entrada. Como las similitudes ya corregidas
de fastText rondan 0,2 (asociación media) y 0,5 (fuerte), un bono de ese tamaño
las complementa sin taparlas.
"""

import csv
import itertools
import math
from collections import Counter
from pathlib import Path

import numpy as np
import simplemma

from llm import AsociacionesLlm
from texto import normalizar

PESO_HUMANAS_POR_DEFECTO = 1.0
PESO_LLM_POR_DEFECTO = 0.5
PESO_PUENTES_POR_DEFECTO = 0.5

# Con una asociación en la posición 6 de la lista, la fuerza baja a la mitad.
POSICION_DE_FUERZA_MEDIA_LLM = 5

# Respuestas de SWOW que no son palabras reales.
RESPUESTAS_IGNORADAS = {"", "na", "unknown word", "unknown", "palabra desconocida"}


class ErrorDeAsociaciones(Exception):
    """El archivo de asociaciones no se pudo leer o no tiene el formato esperado."""


class IndiceDeCandidatas:
    """Busca la posición de una palabra en la lista de candidatas.

    Primero se busca tal cual y luego sin tildes; para las respuestas del modelo de
    lenguaje, si todavía no aparece, se prueba con su lema ("abejas" -> "abeja").
    """

    def __init__(self, candidatas: list[str]):
        self.palabras = candidatas
        self.normalizadas = [normalizar(palabra) for palabra in candidatas]
        self._exacta: dict[str, int] = {}
        self._sin_tildes: dict[str, int] = {}
        for posicion, palabra in enumerate(candidatas):
            self._exacta.setdefault(palabra.lower(), posicion)
            self._sin_tildes.setdefault(self.normalizadas[posicion], posicion)

    def posicion(self, palabra: str, probar_lema: bool = False) -> int | None:
        en_minusculas = palabra.strip().lower()
        if en_minusculas in self._exacta:
            return self._exacta[en_minusculas]
        sin_tildes = normalizar(palabra)
        if sin_tildes in self._sin_tildes:
            return self._sin_tildes[sin_tildes]
        if probar_lema:
            lema = simplemma.lemmatize(en_minusculas, lang="es")
            if lema != en_minusculas:
                return self.posicion(lema)
        return None


class AsociacionesHumanas:
    """Normas de asociación libre de personas (formato SWOW: una fila por participante y palabra)."""

    def __init__(self, respuestas_por_estimulo: dict[str, Counter]):
        self._respuestas = respuestas_por_estimulo
        self._total_por_estimulo = {estimulo: sum(contador.values())
                                    for estimulo, contador in respuestas_por_estimulo.items()}

    @classmethod
    def desde_csv(cls, ruta: Path) -> "AsociacionesHumanas":
        """Lee un CSV de SWOW con las columnas `cue`, `R1`, `R2` y `R3` (por ejemplo SWOW-RP.R70.*.csv)."""
        if not ruta.exists():
            raise ErrorDeAsociaciones(f"No existe el archivo de asociaciones: {ruta}")

        respuestas: dict[str, Counter] = {}
        with open(ruta, encoding="utf-8-sig", newline="") as archivo:
            lector = csv.DictReader(archivo)
            columnas = {nombre.strip().lower(): nombre for nombre in (lector.fieldnames or [])}
            faltan = [c for c in ("cue", "r1", "r2", "r3") if c not in columnas]
            if faltan:
                raise ErrorDeAsociaciones(
                    f"Al archivo {ruta.name} le faltan las columnas {', '.join(faltan)} "
                    f"(tiene: {', '.join(lector.fieldnames or [])}). "
                    "Se espera un CSV de SWOW con las columnas cue, R1, R2 y R3.")

            for fila in lector:
                estimulo = normalizar(fila[columnas["cue"]])
                contador = respuestas.setdefault(estimulo, Counter())
                for columna in ("r1", "r2", "r3"):
                    respuesta = normalizar(fila[columnas[columna]] or "")
                    if respuesta not in RESPUESTAS_IGNORADAS:
                        contador[respuesta] += 1
        return cls(respuestas)

    def _proporcion(self, estimulo: str, respuesta: str) -> float:
        """Proporción de respuestas de `estimulo` que fueron `respuesta`."""
        contador = self._respuestas.get(estimulo)
        if not contador:
            return 0.0
        return contador[respuesta] / self._total_por_estimulo[estimulo]

    def fuerzas(self, palabra: str, candidatas: IndiceDeCandidatas) -> np.ndarray:
        """Fuerza de asociación (0 a 1) entre `palabra` y cada candidata, en cualquier dirección."""
        estimulo = normalizar(palabra)
        fuerzas = np.zeros(len(candidatas.palabras), dtype=np.float32)
        for posicion, candidata_normalizada in enumerate(candidatas.normalizadas):
            proporcion = max(self._proporcion(estimulo, candidata_normalizada),
                             self._proporcion(candidata_normalizada, estimulo))
            fuerzas[posicion] = math.sqrt(proporcion)
        return fuerzas


class Asociaciones:
    """Combina las fuentes de asociación disponibles en un bono de similitud."""

    def __init__(self, humanas: AsociacionesHumanas | None = None, llm: AsociacionesLlm | None = None,
                 peso_humanas: float = PESO_HUMANAS_POR_DEFECTO, peso_llm: float = PESO_LLM_POR_DEFECTO,
                 peso_puentes: float = PESO_PUENTES_POR_DEFECTO):
        self.humanas = humanas
        self.llm = llm
        self.peso_humanas = peso_humanas
        self.peso_llm = peso_llm
        self.peso_puentes = peso_puentes
        self._listas_llm: dict[str, list[str]] = {}
        self._puentes_llm: dict[tuple[str, str], list[str]] = {}

    @property
    def activas(self) -> bool:
        return self.humanas is not None or self.llm is not None

    @property
    def usa_puentes(self) -> bool:
        return self.llm is not None and self.peso_puentes > 0

    def preparar(self, palabras_de_entrada: list[str], objetivos: list[str]) -> None:
        """Hace por adelantado todas las consultas al modelo de lenguaje: las asociaciones de
        cada palabra de entrada y los puentes de cada pareja de objetivos."""
        if self.llm is None:
            return
        self._listas_llm = self.llm.asociaciones_de(palabras_de_entrada)
        if self.usa_puentes:
            parejas = list(itertools.combinations(objetivos, 2))
            self._puentes_llm = self.llm.puentes_de(parejas)

    def bono(self, palabras: list[str], candidatas: IndiceDeCandidatas) -> np.ndarray:
        """Bono de similitud: una fila por candidata y una columna por palabra de entrada."""
        bono = np.zeros((len(candidatas.palabras), len(palabras)), dtype=np.float32)
        for columna, palabra in enumerate(palabras):
            if self.humanas is not None:
                bono[:, columna] += self.peso_humanas * self.humanas.fuerzas(palabra, candidatas)
            if self.llm is not None:
                bono[:, columna] += self.peso_llm * self._fuerzas_de_lista(
                    self._listas_llm.get(palabra, []), candidatas)
                bono[:, columna] += self.peso_puentes * self._fuerzas_de_puentes(palabra, candidatas)
        return bono

    def _fuerzas_de_puentes(self, palabra: str, candidatas: IndiceDeCandidatas) -> np.ndarray:
        """Fuerza como puente de cada candidata entre `palabra` y cualquiera de los demás objetivos.

        Un puente conecta a las DOS palabras de su pareja, así que ambas reciben el bono."""
        fuerzas = np.zeros(len(candidatas.palabras), dtype=np.float32)
        for pareja, lista in self._puentes_llm.items():
            if palabra in pareja:
                fuerzas = np.maximum(fuerzas, self._fuerzas_de_lista(lista, candidatas))
        return fuerzas

    @staticmethod
    def _fuerzas_de_lista(lista: list[str], candidatas: IndiceDeCandidatas) -> np.ndarray:
        """Fuerza (0 a 1) de cada candidata según su posición en una lista ordenada de más a menos fuerte."""
        fuerzas = np.zeros(len(candidatas.palabras), dtype=np.float32)
        for posicion_en_lista, asociada in enumerate(lista):
            posicion = candidatas.posicion(asociada, probar_lema=True)
            if posicion is None:
                continue
            fuerza = 1 / (1 + posicion_en_lista / POSICION_DE_FUERZA_MEDIA_LLM)
            fuerzas[posicion] = max(fuerzas[posicion], fuerza)
        return fuerzas

