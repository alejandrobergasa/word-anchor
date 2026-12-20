"""Utilidades de texto: normalización de palabras y detección de parentesco léxico."""

import unicodedata
from functools import lru_cache

import snowballstemmer

# Dos palabras que comparten al menos este número de letras iniciales se
# consideran de la misma familia (p. ej. "marinero" y "marino" comparten "marin").
LONGITUD_PREFIJO_COMUN = 5

_stemmer_espanol = snowballstemmer.stemmer("spanish")


def quitar_tildes(texto: str) -> str:
    """Elimina tildes y diéresis; la "ñ" pasa a "n" (solo se usa para comparar)."""
    descompuesto = unicodedata.normalize("NFD", texto)
    return "".join(c for c in descompuesto if not unicodedata.combining(c))


def normalizar(palabra: str) -> str:
    """Pasa a minúsculas, quita espacios y tildes: "  LÁPIZ " -> "lapiz"."""
    return quitar_tildes(palabra.strip().lower())


@lru_cache(maxsize=None)
def raiz(palabra: str) -> str:
    """Raíz (stem) de la palabra, sin tildes: "estrellas" -> "estrell"."""
    return quitar_tildes(_stemmer_espanol.stemWord(palabra.strip().lower()))


def longitud_prefijo_comun(a: str, b: str) -> int:
    """Número de letras iniciales que coinciden entre dos palabras."""
    longitud = 0
    for letra_a, letra_b in zip(a, b):
        if letra_a != letra_b:
            break
        longitud += 1
    return longitud


class FiltroDeParentesco:
    """Decide si una candidata está "emparentada" con alguna palabra de entrada.

    Una candidata está emparentada con una palabra de entrada si, tras
    normalizar tildes y mayúsculas, se cumple alguna de estas condiciones:
      1. son iguales,
      2. una contiene a la otra ("mar" y "marinero", "ola" y "consola"),
      3. comparten raíz ("estrella" y "estrellado"),
      4. comparten un prefijo largo ("marino" y "marinero").
    """

    def __init__(self, palabras_de_entrada: list[str]):
        self._palabras_normalizadas = [normalizar(p) for p in palabras_de_entrada]
        self._raices = [raiz(p) for p in palabras_de_entrada]

    def esta_emparentada(self, candidata: str) -> bool:
        candidata_normalizada = normalizar(candidata)
        raiz_candidata = raiz(candidata)

        for palabra, raiz_palabra in zip(self._palabras_normalizadas, self._raices):
            if palabra in candidata_normalizada or candidata_normalizada in palabra:
                return True  # incluye el caso de palabras iguales
            if raiz_candidata == raiz_palabra:
                return True
            if longitud_prefijo_comun(candidata_normalizada, palabra) >= LONGITUD_PREFIJO_COMUN:
                return True
        return False
