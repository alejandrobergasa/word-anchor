"""Plan de juego: reparte TODOS los objetivos en una secuencia de pistas.

En vez de buscar buenas pistas sueltas, busca la mejor forma de cubrir el tablero entero:

  1. Para cada grupo posible de objetivos (de 1 hasta `tamano_maximo_subconjunto`),
     se guardan sus mejores pistas: las de mayor margen (cercanía - riesgo).
  2. Se elige el reparto de objetivos en grupos que, por este orden de prioridad:
       a) deje el menor número de objetivos sin pista,
       b) use el menor número de pistas (menos turnos),
       c) se acerque más al tamaño de grupo ideal (por defecto 3),
       d) tenga el mayor margen total.
  3. Las pistas se ordenan de más segura a menos segura y se simula cada turno:
     ¿elegiría bien un jugador que solo se guía por la pista?
"""

import itertools
from dataclasses import dataclass

import numpy as np

from buscador import Evaluacion, Parametros, Resultado, cercania_del_grupo, margen_de_orden

TAMANO_IDEAL_POR_DEFECTO = 3
PISTAS_GUARDADAS_POR_GRUPO = 5      # la elegida más sus alternativas
ALTERNATIVAS_MOSTRADAS = 3


@dataclass
class Turno:
    pista: Resultado
    alternativas: list[str]             # otras pistas válidas para el mismo grupo
    aciertos_simulados: int             # objetivos del grupo que un jugador elegiría antes del primer error
    primer_error: str | None            # palabra que se interpondría, si no acierta todos
    similitud_del_error: float


@dataclass
class Plan:
    turnos: list[Turno]
    sin_cubrir: list[str]               # objetivos para los que no hay ninguna pista segura


def calcular_opciones_por_grupo(evaluacion: Evaluacion,
                                parametros: Parametros) -> dict[frozenset[str], list[Resultado]]:
    """Las mejores pistas de cada grupo de objetivos que tenga al menos una pista válida."""
    cantidad_objetivos = len(evaluacion.objetivos.palabras)
    tamano_maximo = min(parametros.tamano_maximo_subconjunto, cantidad_objetivos)

    opciones: dict[frozenset[str], list[Resultado]] = {}
    for tamano in range(1, tamano_maximo + 1):
        for indices in itertools.combinations(range(cantidad_objetivos), tamano):
            # La cercanía de un grupo mezcla su objetivo menos parecido con la media del grupo.
            similitudes_del_grupo = evaluacion.similitudes_objetivos[:, list(indices)]
            cercania = cercania_del_grupo(similitudes_del_grupo, parametros.peso_media)
            margen = cercania - evaluacion.riesgo
            es_valida = ((margen_de_orden(similitudes_del_grupo, evaluacion.riesgo) >= parametros.margen_minimo)
                         & (similitudes_del_grupo.min(axis=1) >= parametros.suelo_de_ruido))

            filas_validas = np.flatnonzero(es_valida)
            if filas_validas.size == 0:
                continue
            mejores_filas = filas_validas[np.argsort(-margen[filas_validas])][:PISTAS_GUARDADAS_POR_GRUPO]

            grupo = frozenset(evaluacion.objetivos.palabras[j] for j in indices)
            opciones[grupo] = [evaluacion.resultado(int(fila), indices, parametros)
                               for fila in mejores_filas]
    return opciones


def _coste(pistas: list[Resultado], sin_cubrir: list[str], tamano_ideal: int) -> tuple:
    """Cuanto menor, mejor. Las tuplas se comparan por orden de prioridad (ver el docstring del módulo)."""
    desviacion_del_tamano_ideal = sum(abs(pista.cantidad_cubiertos - tamano_ideal) for pista in pistas)
    margen_total = sum(pista.cercania - pista.riesgo for pista in pistas)
    return (len(sin_cubrir), len(pistas), desviacion_del_tamano_ideal, -margen_total)


def elegir_pistas(opciones: dict[frozenset[str], list[Resultado]], objetivos: list[str],
                  tamano_ideal: int) -> tuple[list[Resultado], list[str]]:
    """Elige el mejor reparto de los objetivos en grupos. Devuelve (pistas, objetivos sin pista).

    Programación dinámica sobre "qué objetivos quedan pendientes": el mejor plan para un
    conjunto pendiente se calcula una sola vez, probando cada grupo que contenga al primer
    objetivo pendiente. Una misma palabra nunca se usa como pista de dos grupos.
    """
    mejores_planes: dict[frozenset[str], tuple[list[Resultado], list[str]]] = {frozenset(): ([], [])}

    def mejor_plan(pendientes: frozenset[str]) -> tuple[list[Resultado], list[str]]:
        if pendientes in mejores_planes:
            return mejores_planes[pendientes]

        primero = next(objetivo for objetivo in objetivos if objetivo in pendientes)

        # Alternativa 1: renunciar a dar pista para el primer objetivo.
        pistas_del_resto, sin_cubrir_del_resto = mejor_plan(pendientes - {primero})
        mejor = (pistas_del_resto, sin_cubrir_del_resto + [primero])

        # Alternativa 2: cubrir el primer objetivo con cada grupo posible.
        for grupo, pistas_posibles in opciones.items():
            if primero not in grupo or not grupo <= pendientes:
                continue
            pistas_del_resto, sin_cubrir_del_resto = mejor_plan(pendientes - grupo)
            palabras_usadas = {pista.palabra for pista in pistas_del_resto}
            pista = next((p for p in pistas_posibles if p.palabra not in palabras_usadas), None)
            if pista is None:
                continue
            propuesta = ([pista] + pistas_del_resto, sin_cubrir_del_resto)
            if _coste(*propuesta, tamano_ideal) < _coste(*mejor, tamano_ideal):
                mejor = propuesta

        mejores_planes[pendientes] = mejor
        return mejor

    return mejor_plan(frozenset(objetivos))


def _simular_turno(evaluacion: Evaluacion, fila: int, objetivos_pendientes: set[str],
                   objetivos_del_grupo: list[str]) -> tuple[int, str | None, float]:
    """Simula a un jugador que ordena el tablero restante solo por similitud con la pista.

    Devuelve (objetivos del grupo que elige antes del primer error, primer error, su similitud).
    Un objetivo de otro turno que aparezca antes no cuenta como error: es un acierto extra.
    """
    tablero = []   # (similitud, palabra, es_objetivo)
    for j, palabra in enumerate(evaluacion.objetivos.palabras):
        if palabra in objetivos_pendientes:
            tablero.append((evaluacion.similitudes_objetivos[fila, j], palabra, True))
    for j, palabra in enumerate(evaluacion.evitar.palabras):
        tablero.append((evaluacion.similitudes_evitar[fila, j], palabra, False))
    for j, palabra in enumerate(evaluacion.criticas.palabras):
        tablero.append((evaluacion.similitudes_criticas[fila, j], palabra, False))
    tablero.sort(key=lambda elemento: elemento[0], reverse=True)

    aciertos = 0
    for similitud, palabra, es_objetivo in tablero:
        if not es_objetivo:
            return aciertos, palabra, float(similitud)
        if palabra in objetivos_del_grupo:
            aciertos += 1
    return aciertos, None, 0.0


def crear_plan(evaluacion: Evaluacion, parametros: Parametros,
               tamano_ideal: int = TAMANO_IDEAL_POR_DEFECTO) -> Plan:
    """Calcula el plan completo: pistas elegidas, ordenadas y simuladas turno a turno."""
    opciones = calcular_opciones_por_grupo(evaluacion, parametros)
    pistas, sin_cubrir = elegir_pistas(opciones, evaluacion.objetivos.palabras, tamano_ideal)

    # Primero las pistas con más margen: son las más seguras.
    pistas.sort(key=lambda pista: pista.cercania - pista.riesgo, reverse=True)
    palabras_del_plan = {pista.palabra for pista in pistas}
    fila_de_cada_candidata = {palabra: fila for fila, palabra in enumerate(evaluacion.palabras)}

    turnos = []
    objetivos_pendientes = set(evaluacion.objetivos.palabras) - set(sin_cubrir)
    for pista in pistas:
        grupo = frozenset(pista.objetivos_cubiertos)
        alternativas = [p.palabra for p in opciones[grupo]
                        if p.palabra not in palabras_del_plan][:ALTERNATIVAS_MOSTRADAS]
        aciertos, primer_error, similitud_del_error = _simular_turno(
            evaluacion, fila_de_cada_candidata[pista.palabra], objetivos_pendientes,
            pista.objetivos_cubiertos)
        turnos.append(Turno(pista, alternativas, aciertos, primer_error, similitud_del_error))
        objetivos_pendientes -= grupo   # se supone que el jugador acierta el grupo
    return Plan(turnos, sin_cubrir)
