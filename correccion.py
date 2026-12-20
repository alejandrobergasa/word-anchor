"""Corrección de la "similitud de fondo" de los embeddings.

En fastText casi todas las palabras comunes tienen una similitud coseno de
0,2-0,4 entre sí, simplemente porque los vectores comparten unas pocas
direcciones dominantes (efecto de frecuencia y de tipo gramatical). Ese ruido de
fondo no indica relación semántica real y distorsiona la puntuación, sobre todo
al multiplicar el riesgo de las palabras críticas.

La técnica estándar ("all-but-the-top", Mu y Viswanath, 2018) consiste en:
  1. restar el vector medio del vocabulario,
  2. eliminar las primeras direcciones principales (las más dominantes),
  3. volver a normalizar los vectores a longitud 1.
"""

import numpy as np

COMPONENTES_A_ELIMINAR_POR_DEFECTO = 3


class CorreccionDeFondo:
    """Se ajusta una vez con los vectores del vocabulario y se aplica a cualquier vector."""

    def __init__(self, vectores_de_referencia: np.ndarray,
                 componentes_a_eliminar: int = COMPONENTES_A_ELIMINAR_POR_DEFECTO):
        self._media = vectores_de_referencia.mean(axis=0)
        self._direcciones_dominantes = np.empty((0, vectores_de_referencia.shape[1]), dtype=np.float32)

        if componentes_a_eliminar > 0:
            centrados = vectores_de_referencia - self._media
            # Las filas de `vt` son las direcciones principales, de mayor a menor varianza.
            _, _, vt = np.linalg.svd(centrados, full_matrices=False)
            self._direcciones_dominantes = vt[:componentes_a_eliminar].astype(np.float32)

    def aplicar(self, vectores: np.ndarray) -> np.ndarray:
        """Devuelve los vectores corregidos y normalizados (una fila por palabra)."""
        centrados = vectores - self._media
        proyeccion_en_dominantes = (centrados @ self._direcciones_dominantes.T) @ self._direcciones_dominantes
        corregidos = centrados - proyeccion_en_dominantes
        longitudes = np.linalg.norm(corregidos, axis=1, keepdims=True)
        return corregidos / np.maximum(longitudes, 1e-8)
