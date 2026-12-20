"""Núcleo de la búsqueda: puntúa cada candidata frente a objetivos, palabras a evitar y críticas.

Para una candidata `c` y un subconjunto `S` de objetivos:

    cercanía(c, S) = (1 - peso_media) * mínima similitud con S   (el eslabón más débil)
                     + peso_media * similitud media con S        (la asociación en conjunto)
    riesgo(c)      = máxima similitud entre c y las palabras a evitar
                     (la de las críticas se multiplica por `factor_critico`)
    margen         = cercanía - riesgo
    puntuación     = |S| ** peso_cobertura * margen
                     (solo si `margen_de_orden` es suficiente)

Lo que decide si una pista sirve es el ORDEN, no la cercanía absoluta: quien recibe la pista
ordena todas las palabras por similitud con ella, y "miel" sirve para "oso" aunque se parezcan
poco, mientras "oso" quede por encima de las palabras a evitar. Por eso la condición de validez es

    margen_de_orden = mínima similitud con S - riesgo >= margen_minimo

es decir, el objetivo MÁS DÉBIL de S debe quedar por encima de la palabra a evitar más peligrosa
con un margen de seguridad. No se pide que la pista esté "cerca" de los objetivos, salvo un suelo
mínimo contra el ruido: entre palabras al azar la similitud ronda 0 ± 0,07, y entre miles de
candidatas y cientos de grupos siempre habría alguna que supere por casualidad a las palabras a
evitar. Con `suelo_de_ruido` (0,10) esas coincidencias se descartan. La puntuación mezcla
además la media con el mínimo para preferir, entre pistas igual de seguras, las más fuertes.

Elevar |S| a `peso_cobertura` (por defecto 3) premia cubrir más objetivos, pero solo
cuando se mantiene un margen de seguridad sobre las palabras a evitar. Con peso 1 la
puntuación sería proporcional al número de objetivos; con pesos mayores, la cobertura
domina cada vez más sobre la fuerza de la asociación con un solo objetivo.

Atajo importante: tanto el mínimo como la media crecen al sustituir un objetivo por otro
más similar, así que el mejor subconjunto de tamaño n siempre está formado por los n
objetivos MÁS similares a la candidata. Basta ordenar las similitudes de cada candidata;
es equivalente a probar todos los subconjuntos (el test `tests/test_buscador.py` lo
comprueba por fuerza bruta).
"""

from dataclasses import dataclass

import numpy as np

from texto import FiltroDeParentesco


@dataclass
class Parametros:
    margen_minimo: float = 0.05          # el objetivo más débil debe superar al riesgo en al menos esto
    tamano_maximo_subconjunto: int = 4   # máximo de objetivos que una candidata puede cubrir
    factor_critico: float = 3.0          # multiplicador del riesgo de las palabras críticas
    suelo_de_ruido: float = 0.10         # similitud mínima con cada objetivo (ver el docstring)
    peso_cobertura: float = 3.0          # exponente que premia cubrir más objetivos
    peso_media: float = 0.35             # parte de la cercanía que viene de la similitud media
    cantidad_resultados: int = 10


def cercania_del_grupo(similitudes: np.ndarray, peso_media: float) -> np.ndarray:
    """Cercanía de cada candidata a un grupo de objetivos.

    `similitudes` tiene una fila por candidata y una columna por objetivo del grupo.
    """
    return (1 - peso_media) * similitudes.min(axis=1) + peso_media * similitudes.mean(axis=1)


def margen_de_orden(similitudes: np.ndarray, riesgo: np.ndarray) -> np.ndarray:
    """Cuánto queda el objetivo más débil del grupo por encima de la palabra más peligrosa."""
    return similitudes.min(axis=1) - riesgo


@dataclass
class GrupoDePalabras:
    """Lista de palabras con sus vectores unitarios (una fila por palabra).

    `bono` es opcional y solo se usa en los grupos de entrada (objetivos, evitar,
    críticas): una matriz (candidatas, palabras del grupo) que se suma a la
    similitud coseno para incorporar asociaciones de personas o de un modelo de
    lenguaje (ver `asociaciones.py`).
    """

    palabras: list[str]
    vectores: np.ndarray
    bono: np.ndarray | None = None


@dataclass
class Resultado:
    palabra: str
    objetivos_cubiertos: list[str]       # de más a menos similar a la candidata
    cercania: float
    riesgo: float
    puntuacion: float
    palabra_peligrosa: str | None        # la palabra a evitar (o crítica) más peligrosa
    similitud_peligrosa: float           # su similitud real, sin multiplicar
    peligrosa_es_critica: bool

    @property
    def cantidad_cubiertos(self) -> int:
        return len(self.objetivos_cubiertos)


def _calcular_riesgo(similitudes_evitar: np.ndarray, similitudes_criticas: np.ndarray,
                     factor_critico: float):
    """Riesgo de cada candidata y la palabra que lo causa.

    Devuelve (riesgo, indice_palabra_peligrosa, es_critica); cada uno con una
    entrada por candidata. Los índices son relativos a la lista de su grupo
    (evitar o críticas), según indique `es_critica`.
    """
    cantidad_candidatas = max(similitudes_evitar.shape[0], similitudes_criticas.shape[0])
    riesgo = np.zeros(cantidad_candidatas, dtype=np.float32)
    indice_peligrosa = np.zeros(cantidad_candidatas, dtype=int)
    es_critica = np.zeros(cantidad_candidatas, dtype=bool)

    # Las similitudes negativas no son un riesgo: se recortan a 0 (así el factor
    # crítico nunca convierte una similitud negativa en un "bonus").
    if similitudes_evitar.shape[1] > 0:
        riesgo = np.clip(similitudes_evitar, 0, None).max(axis=1)
        indice_peligrosa = similitudes_evitar.argmax(axis=1)

    if similitudes_criticas.shape[1] > 0:
        riesgo_critico = factor_critico * np.clip(similitudes_criticas, 0, None).max(axis=1)
        # Si no hay palabras a evitar, la palabra más peligrosa es siempre una crítica.
        es_critica = (riesgo_critico > riesgo) | (similitudes_evitar.shape[1] == 0)
        riesgo = np.where(es_critica, riesgo_critico, riesgo)
        indice_peligrosa = np.where(es_critica, similitudes_criticas.argmax(axis=1), indice_peligrosa)

    return riesgo, indice_peligrosa, es_critica


def _similitudes(vectores_candidatas: np.ndarray, grupo: GrupoDePalabras,
                 candidatas_conservadas: list[int]) -> np.ndarray:
    """Similitud de cada candidata conservada con cada palabra del grupo."""
    similitudes = vectores_candidatas @ grupo.vectores.T
    if grupo.bono is not None:
        similitudes = similitudes + grupo.bono[candidatas_conservadas]
        # Una similitud no tiene sentido por encima de 1 (coseno máximo).
        similitudes = np.minimum(similitudes, 1.0)
    return similitudes


@dataclass
class Evaluacion:
    """Similitudes y riesgo de todas las candidatas que no están emparentadas con la entrada.

    Es lo que comparten la búsqueda normal (`buscar`) y el plan de juego
    (`planificador.py`). Las matrices tienen una fila por candidata conservada.
    """

    palabras: list[str]
    objetivos: GrupoDePalabras
    evitar: GrupoDePalabras
    criticas: GrupoDePalabras
    similitudes_objetivos: np.ndarray    # (candidatas, objetivos)
    similitudes_evitar: np.ndarray       # (candidatas, evitar)
    similitudes_criticas: np.ndarray     # (candidatas, críticas)
    riesgo: np.ndarray                   # (candidatas,)
    indice_peligrosa: np.ndarray         # (candidatas,)
    es_critica: np.ndarray               # (candidatas,)

    def resultado(self, fila: int, indices_objetivos, parametros: Parametros) -> Resultado:
        """Resultado de la candidata `fila` cubriendo exactamente esos objetivos."""
        indices = sorted(indices_objetivos, key=lambda j: -self.similitudes_objetivos[fila, j])
        similitudes_del_grupo = self.similitudes_objetivos[fila:fila + 1, indices]
        cercania = float(cercania_del_grupo(similitudes_del_grupo, parametros.peso_media)[0])
        riesgo = float(self.riesgo[fila])

        grupo_peligroso = self.criticas if self.es_critica[fila] else self.evitar
        similitudes_peligrosas = self.similitudes_criticas if self.es_critica[fila] else self.similitudes_evitar
        hay_peligro = len(grupo_peligroso.palabras) > 0

        return Resultado(
            palabra=self.palabras[fila],
            objetivos_cubiertos=[self.objetivos.palabras[j] for j in indices],
            cercania=cercania,
            riesgo=riesgo,
            puntuacion=(len(indices) ** parametros.peso_cobertura) * (cercania - riesgo),
            palabra_peligrosa=grupo_peligroso.palabras[self.indice_peligrosa[fila]] if hay_peligro else None,
            similitud_peligrosa=(float(similitudes_peligrosas[fila, self.indice_peligrosa[fila]])
                                 if hay_peligro else 0.0),
            peligrosa_es_critica=bool(self.es_critica[fila]),
        )


def evaluar_candidatas(candidatas: GrupoDePalabras, objetivos: GrupoDePalabras, evitar: GrupoDePalabras,
                       criticas: GrupoDePalabras, factor_critico: float) -> Evaluacion:
    """Descarta las candidatas emparentadas con la entrada y calcula similitudes y riesgo."""
    # 1. Descartar candidatas emparentadas con cualquier palabra de entrada.
    palabras_de_entrada = objetivos.palabras + evitar.palabras + criticas.palabras
    filtro = FiltroDeParentesco(palabras_de_entrada)
    conservar = [i for i, palabra in enumerate(candidatas.palabras)
                 if not filtro.esta_emparentada(palabra)]
    vectores = candidatas.vectores[conservar]

    # 2. Similitud coseno (los vectores son unitarios, basta el producto escalar)
    #    más el bono de asociación, si lo hay.
    similitudes_objetivos = _similitudes(vectores, objetivos, conservar)
    similitudes_evitar = _similitudes(vectores, evitar, conservar)
    similitudes_criticas = _similitudes(vectores, criticas, conservar)
    riesgo, indice_peligrosa, es_critica = _calcular_riesgo(
        similitudes_evitar, similitudes_criticas, factor_critico)

    return Evaluacion(
        palabras=[candidatas.palabras[i] for i in conservar],
        objetivos=objetivos, evitar=evitar, criticas=criticas,
        similitudes_objetivos=similitudes_objetivos,
        similitudes_evitar=similitudes_evitar,
        similitudes_criticas=similitudes_criticas,
        riesgo=riesgo, indice_peligrosa=indice_peligrosa, es_critica=es_critica,
    )


def buscar(candidatas: GrupoDePalabras, objetivos: GrupoDePalabras, evitar: GrupoDePalabras,
           criticas: GrupoDePalabras, parametros: Parametros) -> list[Resultado]:
    """Devuelve las mejores candidatas, ordenadas de mayor a menor puntuación."""
    evaluacion = evaluar_candidatas(candidatas, objetivos, evitar, criticas, parametros.factor_critico)
    palabras = evaluacion.palabras
    similitudes_objetivos = evaluacion.similitudes_objetivos
    riesgo = evaluacion.riesgo

    # 3. Para cada candidata, ordenar los objetivos de más a menos similar.
    orden_objetivos = np.argsort(-similitudes_objetivos, axis=1)
    similitudes_ordenadas = np.take_along_axis(similitudes_objetivos, orden_objetivos, axis=1)

    # 4. Puntuar cada tamaño de subconjunto posible y quedarse con el mejor.
    tamano_maximo = min(parametros.tamano_maximo_subconjunto, len(objetivos.palabras))
    if tamano_maximo < 1:
        return []
    cantidad_candidatas = len(palabras)
    puntuaciones = np.full((cantidad_candidatas, tamano_maximo), -np.inf, dtype=np.float32)
    for tamano in range(1, tamano_maximo + 1):
        similitudes_del_grupo = similitudes_ordenadas[:, :tamano]    # los n objetivos más cercanos
        cercania = cercania_del_grupo(similitudes_del_grupo, parametros.peso_media)
        margen = cercania - riesgo
        es_valida = ((margen_de_orden(similitudes_del_grupo, riesgo) >= parametros.margen_minimo)
                     & (similitudes_del_grupo[:, -1] >= parametros.suelo_de_ruido))
        puntuaciones[es_valida, tamano - 1] = (tamano ** parametros.peso_cobertura) * margen[es_valida]

    mejor_tamano = puntuaciones.argmax(axis=1) + 1
    mejor_puntuacion = puntuaciones.max(axis=1)

    # 5. Construir el top de resultados con las candidatas que tienen alguna opción válida.
    indices_validos = np.flatnonzero(np.isfinite(mejor_puntuacion))
    indices_top = indices_validos[np.argsort(-mejor_puntuacion[indices_validos])]
    indices_top = indices_top[: parametros.cantidad_resultados]

    return [evaluacion.resultado(i, orden_objetivos[i, :int(mejor_tamano[i])], parametros)
            for i in indices_top]
