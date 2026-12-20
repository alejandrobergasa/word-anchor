"""Espacio vectorial de palabras: fastText, opcionalmente combinado con Numberbatch.

Cada fuente se corrige por separado (ver `correccion.py`). Para combinarlas se
concatenan sus vectores escalados con las raíces de los pesos:

    vector = [ sqrt(1 - peso) * fastText,  sqrt(peso) * numberbatch ]

Así el producto escalar de dos vectores es exactamente la media ponderada de las
dos similitudes coseno:  (1 - peso) * sim_fastText + peso * sim_numberbatch.
Los demás módulos no necesitan saber si hay una o dos fuentes.
"""

import numpy as np

from correccion import CorreccionDeFondo
from embeddings import Embeddings
from numberbatch import Numberbatch
from vocabulario import Vocabulario

PESO_NUMBERBATCH_POR_DEFECTO = 0.5


class EspacioSemantico:
    def __init__(self, embeddings: Embeddings, vocabulario: Vocabulario,
                 numberbatch: Numberbatch | None = None,
                 peso_numberbatch: float = PESO_NUMBERBATCH_POR_DEFECTO):
        self._embeddings = embeddings
        self._numberbatch = numberbatch
        self._peso_numberbatch = peso_numberbatch if numberbatch is not None else 0.0

        self.palabras, posiciones_fasttext, posiciones_numberbatch = self._candidatas_con_vector(vocabulario)

        vectores_fasttext = embeddings.vectores_unitarios(posiciones_fasttext)
        self._correccion_fasttext = CorreccionDeFondo(vectores_fasttext)
        partes_fasttext = self._correccion_fasttext.aplicar(vectores_fasttext)

        self._correccion_numberbatch: CorreccionDeFondo | None = None
        partes_numberbatch = None
        if numberbatch is not None:
            vectores_numberbatch = numberbatch.vectores_unitarios(posiciones_numberbatch)
            self._correccion_numberbatch = CorreccionDeFondo(vectores_numberbatch)
            partes_numberbatch = self._correccion_numberbatch.aplicar(vectores_numberbatch)

        self.vectores_candidatas = self._combinar(partes_fasttext, partes_numberbatch)
        self.dimensiones = self.vectores_candidatas.shape[1]

    def _candidatas_con_vector(self, vocabulario: Vocabulario):
        """Con Numberbatch solo sirven las candidatas que también tienen vector en él."""
        if self._numberbatch is None:
            return vocabulario.palabras, vocabulario.posiciones, None

        palabras, posiciones_fasttext, posiciones_numberbatch = [], [], []
        for palabra, posicion in zip(vocabulario.palabras, vocabulario.posiciones):
            posicion_numberbatch = self._numberbatch.posicion(palabra)
            if posicion_numberbatch is not None:
                palabras.append(palabra)
                posiciones_fasttext.append(posicion)
                posiciones_numberbatch.append(posicion_numberbatch)
        return palabras, posiciones_fasttext, posiciones_numberbatch

    def _combinar(self, partes_fasttext: np.ndarray, partes_numberbatch: np.ndarray | None) -> np.ndarray:
        if partes_numberbatch is None:
            return partes_fasttext
        return np.hstack([np.sqrt(1 - self._peso_numberbatch) * partes_fasttext,
                          np.sqrt(self._peso_numberbatch) * partes_numberbatch])

    def conoce(self, palabra: str) -> bool:
        """Una palabra de entrada es válida si fastText tiene su vector."""
        return self._embeddings.posicion(palabra) is not None

    def vectores_de(self, palabras: list[str]) -> np.ndarray:
        """Vectores de palabras de entrada (una fila por palabra). Deben existir en fastText."""
        posiciones = [self._embeddings.posicion(palabra) for palabra in palabras]
        partes_fasttext = self._correccion_fasttext.aplicar(self._embeddings.vectores_unitarios(posiciones))
        if self._numberbatch is None:
            return partes_fasttext

        filas = []
        for palabra, parte_fasttext in zip(palabras, partes_fasttext):
            posicion_numberbatch = self._numberbatch.posicion(palabra)
            if posicion_numberbatch is None:
                # Sin vector en Numberbatch: se usa solo fastText, con el peso que haga que el
                # producto escalar siga siendo su similitud coseno (no la mitad).
                parte_numberbatch = np.zeros(self.dimensiones - len(parte_fasttext), dtype=np.float32)
                filas.append(np.concatenate([parte_fasttext / np.sqrt(1 - self._peso_numberbatch),
                                             parte_numberbatch]))
            else:
                vector = self._numberbatch.vectores_unitarios([posicion_numberbatch])
                parte_numberbatch = self._correccion_numberbatch.aplicar(vector)[0]
                filas.append(self._combinar(parte_fasttext[None, :], parte_numberbatch[None, :])[0])
        return np.stack(filas)
