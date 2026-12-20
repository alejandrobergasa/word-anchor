"""Modo de verificación: ordena todas las palabras por similitud con una pista.

Simula a alguien que solo se guía por la pista (la candidata): ¿qué palabras
elegiría primero? Si antes de agotar los objetivos aparece una palabra a evitar,
la pista es arriesgada.
"""

from dataclasses import dataclass

import numpy as np

from buscador import GrupoDePalabras

CATEGORIA_OBJETIVO = "objetivo"
CATEGORIA_EVITAR = "evitar"
CATEGORIA_CRITICA = "crítica"


@dataclass
class PalabraOrdenada:
    palabra: str
    categoria: str
    similitud: float


def ordenar_por_similitud(vector_pista: np.ndarray, objetivos: GrupoDePalabras,
                          evitar: GrupoDePalabras, criticas: GrupoDePalabras,
                          bono_por_palabra: dict[str, float] | None = None) -> list[PalabraOrdenada]:
    """Todas las palabras de entrada, de más a menos similar a la pista.

    `bono_por_palabra` suma a la similitud de cada palabra de entrada su
    asociación con la pista (personas o modelo de lenguaje), si se ha pedido.
    """
    bono_por_palabra = bono_por_palabra or {}
    grupos = [
        (CATEGORIA_OBJETIVO, objetivos),
        (CATEGORIA_EVITAR, evitar),
        (CATEGORIA_CRITICA, criticas),
    ]
    palabras: list[PalabraOrdenada] = []
    for categoria, grupo in grupos:
        similitudes = grupo.vectores @ vector_pista
        for palabra, similitud in zip(grupo.palabras, similitudes):
            similitud_total = float(similitud) + bono_por_palabra.get(palabra, 0.0)
            palabras.append(PalabraOrdenada(palabra, categoria, similitud_total))

    return sorted(palabras, key=lambda p: p.similitud, reverse=True)


def objetivos_antes_del_primer_error(ordenadas: list[PalabraOrdenada]) -> int:
    """Cuántos objetivos seguidos aparecen al principio antes de la primera
    palabra que no es objetivo."""
    cantidad = 0
    for palabra in ordenadas:
        if palabra.categoria != CATEGORIA_OBJETIVO:
            break
        cantidad += 1
    return cantidad
