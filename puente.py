"""Búsqueda semántica de palabras "puente" en español.

Encuentra palabras cercanas a varias palabras objetivo a la vez y lejanas a las
palabras a evitar (y mucho más lejanas de las críticas).

Ejemplos:
    python puente.py --json ejemplos/ejemplo1.json
    python puente.py --objetivo luna playa ola --evitar banco tren --critica piscina
    python puente.py --verificar oleaje --json ejemplos/ejemplo1.json
    python puente.py --plan --json ejemplos/ejemplo_partida.json
"""

import argparse
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from asociaciones import (Asociaciones, AsociacionesHumanas, ErrorDeAsociaciones, IndiceDeCandidatas,
                          PESO_HUMANAS_POR_DEFECTO, PESO_LLM_POR_DEFECTO, PESO_PUENTES_POR_DEFECTO)
from buscador import GrupoDePalabras, Parametros, Resultado, buscar, evaluar_candidatas
from embeddings import FILAS_POR_DEFECTO, Embeddings
from espacio import PESO_NUMBERBATCH_POR_DEFECTO, EspacioSemantico
from numberbatch import Numberbatch
from llm import (ASOCIACIONES_POR_DEFECTO, AsociacionesLlm, ErrorDeLlm, MODELO_POR_DEFECTO,
                 PUENTES_POR_DEFECTO, VARIABLE_CLAVE_API)
from planificador import TAMANO_IDEAL_POR_DEFECTO, Plan, crear_plan
from texto import normalizar
from verificacion import ordenar_por_similitud, objetivos_antes_del_primer_error
from vocabulario import TAMANO_POR_DEFECTO, ZIPF_MINIMO_POR_DEFECTO, cargar_o_construir_vocabulario

# Por debajo de esta similitud media entre objetivos se avisa al usuario.
SIMILITUD_MEDIA_MINIMA_ENTRE_OBJETIVOS = 0.15


class ErrorDeUso(Exception):
    """Error en los datos de entrada que se muestra al usuario sin traza técnica."""


@dataclass
class Entrada:
    objetivo: list[str] = field(default_factory=list)
    evitar: list[str] = field(default_factory=list)
    criticas: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Lectura y validación de la entrada
# ---------------------------------------------------------------------------

def crear_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Busca palabras cercanas a varios objetivos y lejanas a las palabras a evitar.")

    entrada = parser.add_argument_group("palabras de entrada")
    entrada.add_argument("--json", type=Path, metavar="ARCHIVO",
                         help='JSON con las claves "objetivo", "evitar" y "criticas".')
    entrada.add_argument("--objetivo", nargs="+", metavar="PALABRA",
                         help="Palabras objetivo (sustituye a las del JSON).")
    entrada.add_argument("--evitar", nargs="+", metavar="PALABRA",
                         help="Palabras a evitar (sustituye a las del JSON).")
    entrada.add_argument("--critica", "--criticas", nargs="+", metavar="PALABRA", dest="criticas",
                         help="Palabras críticas: acercarse a ellas se penaliza mucho más.")

    ajustes = parser.add_argument_group("ajustes de la búsqueda")
    ajustes.add_argument("--margen-minimo", type=float, default=Parametros.margen_minimo,
                         help="Margen mínimo de seguridad: el objetivo más débil debe superar a la palabra "
                              "a evitar más peligrosa en al menos esto (por defecto %(default)s).")
    ajustes.add_argument("--max-subconjunto", type=int, default=Parametros.tamano_maximo_subconjunto,
                         help="Máximo de objetivos que puede cubrir una candidata (por defecto %(default)s).")
    ajustes.add_argument("--factor-critico", type=float, default=Parametros.factor_critico,
                         help="Multiplicador del riesgo de las palabras críticas (por defecto %(default)s).")
    ajustes.add_argument("--suelo-de-ruido", type=float, default=Parametros.suelo_de_ruido,
                         help="Similitud mínima con cada objetivo cubierto, para descartar coincidencias de azar "
                              "(por defecto %(default)s; entre palabras al azar la similitud ronda 0 ± 0.07).")
    ajustes.add_argument("--peso-cobertura", type=float, default=Parametros.peso_cobertura,
                         help="Exponente que premia cubrir más objetivos: puntuación = n^peso x margen "
                              "(por defecto %(default)s; 1 = lineal).")
    ajustes.add_argument("--peso-media", type=float, default=Parametros.peso_media,
                         help="Cuánto cuenta la similitud media con los objetivos cubiertos, además de la "
                              "del menos cercano (por defecto %(default)s; 0 = solo el menos cercano).")
    ajustes.add_argument("--top", type=int, default=Parametros.cantidad_resultados,
                         help="Cantidad de resultados a mostrar (por defecto %(default)s).")
    ajustes.add_argument("--tamano-vocabulario", type=int, default=TAMANO_POR_DEFECTO,
                         help="Número máximo de palabras candidatas (por defecto %(default)s).")
    ajustes.add_argument("--zipf-minimo", type=float, default=ZIPF_MINIMO_POR_DEFECTO,
                         help="Frecuencia mínima (escala Zipf de wordfreq) de las candidatas; "
                              "más alto = palabras más comunes (por defecto %(default)s; 0 = sin filtro).")
    ajustes.add_argument("--sin-numberbatch", action="store_true",
                         help="Usa solo fastText. Por defecto se combina con ConceptNet Numberbatch, "
                              "que añade conocimiento de sentido común (descarga ~1 GB la primera vez).")
    ajustes.add_argument("--peso-numberbatch", type=float, default=PESO_NUMBERBATCH_POR_DEFECTO,
                         help="Peso de Numberbatch frente a fastText, de 0 a 1 (por defecto %(default)s).")

    asociaciones = parser.add_argument_group(
        "asociaciones adicionales (ver README)",
        "Complementan los vectores con asociaciones culturales, como oso -> miel.")
    asociaciones.add_argument("--swow", type=Path, metavar="ARCHIVO.csv", default=os.environ.get("PUENTE_SWOW"),
                              help="CSV de asociaciones humanas SWOW-RP (columnas cue, R1, R2, R3). "
                                   "También se puede indicar con la variable PUENTE_SWOW.")
    asociaciones.add_argument("--llm", action="store_true",
                              help=f"Añade las asociaciones de un modelo de lenguaje. Envía las palabras de "
                                   f"entrada a la API de Claude (Anthropic); requiere la variable {VARIABLE_CLAVE_API}.")
    asociaciones.add_argument("--llm-modelo", default=MODELO_POR_DEFECTO,
                              help="Modelo de Claude (por defecto %(default)s).")
    asociaciones.add_argument("--llm-asociaciones", type=int, default=ASOCIACIONES_POR_DEFECTO,
                              help="Asociaciones que se piden por palabra (por defecto %(default)s).")
    asociaciones.add_argument("--llm-puentes", type=int, default=PUENTES_POR_DEFECTO,
                              help="Palabras puente que se piden por pareja de objetivos (por defecto %(default)s).")
    asociaciones.add_argument("--peso-humanas", type=float, default=PESO_HUMANAS_POR_DEFECTO,
                              help="Peso de las asociaciones humanas (por defecto %(default)s).")
    asociaciones.add_argument("--peso-llm", type=float, default=PESO_LLM_POR_DEFECTO,
                              help="Peso de las asociaciones del modelo de lenguaje (por defecto %(default)s).")
    asociaciones.add_argument("--peso-puentes", type=float, default=PESO_PUENTES_POR_DEFECTO,
                              help="Peso de las palabras puente entre parejas de objetivos "
                                   "(por defecto %(default)s; 0 las desactiva).")

    modo = parser.add_argument_group("modos alternativos")
    modo.add_argument("--verificar", metavar="CANDIDATA",
                      help="En vez de buscar, ordena todas las palabras de entrada por "
                           "similitud con esta candidata.")
    modo.add_argument("--plan", action="store_true",
                      help="En vez de buscar pistas sueltas, genera un plan de juego: una "
                           "secuencia de pistas que cubre todos los objetivos.")
    modo.add_argument("--tamano-ideal", type=int, default=TAMANO_IDEAL_POR_DEFECTO,
                      help="Con --plan, número de objetivos por pista al que se intenta acercar "
                           "el reparto (por defecto %(default)s).")

    modelo = parser.add_argument_group("modelo y caché")
    modelo.add_argument("--cache-dir", type=Path,
                        help="Carpeta del caché (por defecto ~/.cache/puente o la variable PUENTE_CACHE).")
    modelo.add_argument("--filas-cache", type=int, default=FILAS_POR_DEFECTO,
                        help="Palabras de fastText que se guardan al crear el caché (por defecto %(default)s).")
    modelo.add_argument("--rehacer-cache", action="store_true",
                        help="Vuelve a descargar el modelo y reconstruye el caché.")
    return parser


def leer_json(ruta: Path) -> Entrada:
    try:
        contenido = json.loads(ruta.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ErrorDeUso(f"No existe el archivo JSON: {ruta}")
    except json.JSONDecodeError as error:
        raise ErrorDeUso(f"El archivo {ruta} no es un JSON válido: {error}")

    entrada = Entrada()
    for clave in ("objetivo", "evitar", "criticas"):
        palabras = contenido.get(clave, [])
        if not isinstance(palabras, list) or not all(isinstance(p, str) for p in palabras):
            raise ErrorDeUso(f'En {ruta}, "{clave}" debe ser una lista de palabras.')
        setattr(entrada, clave, palabras)
    return entrada


def construir_entrada(argumentos: argparse.Namespace) -> Entrada:
    """Une el JSON (si se indicó) con los argumentos; los argumentos tienen prioridad."""
    entrada = leer_json(argumentos.json) if argumentos.json else Entrada()
    if argumentos.objetivo:
        entrada.objetivo = argumentos.objetivo
    if argumentos.evitar:
        entrada.evitar = argumentos.evitar
    if argumentos.criticas:
        entrada.criticas = argumentos.criticas

    entrada.objetivo = quitar_repetidas(entrada.objetivo)
    entrada.evitar = quitar_repetidas(entrada.evitar)
    entrada.criticas = quitar_repetidas(entrada.criticas)
    validar_entrada(entrada)
    return entrada


def quitar_repetidas(palabras: list[str]) -> list[str]:
    """Quita palabras repetidas (ignorando tildes y mayúsculas) conservando el orden."""
    vistas = set()
    resultado = []
    for palabra in palabras:
        clave = normalizar(palabra)
        if clave and clave not in vistas:
            vistas.add(clave)
            resultado.append(palabra.strip().lower())
    return resultado


def validar_entrada(entrada: Entrada) -> None:
    if not entrada.objetivo:
        raise ErrorDeUso("Hace falta al menos una palabra objetivo (--objetivo o el JSON).")

    grupo_de_cada_palabra: dict[str, str] = {}
    grupos = (("objetivo", entrada.objetivo), ("evitar", entrada.evitar), ("críticas", entrada.criticas))
    for nombre_grupo, palabras in grupos:
        for palabra in palabras:
            clave = normalizar(palabra)
            if clave in grupo_de_cada_palabra:
                raise ErrorDeUso(f'La palabra "{palabra}" aparece en "{grupo_de_cada_palabra[clave]}" '
                                 f'y en "{nombre_grupo}".')
            grupo_de_cada_palabra[clave] = nombre_grupo


def validar_parametros(argumentos: argparse.Namespace) -> None:
    if argumentos.max_subconjunto < 1:
        raise ErrorDeUso("--max-subconjunto debe ser al menos 1.")
    if argumentos.tamano_ideal < 1:
        raise ErrorDeUso("--tamano-ideal debe ser al menos 1.")
    if not 0 <= argumentos.peso_media <= 1:
        raise ErrorDeUso("--peso-media debe estar entre 0 y 1.")
    if not 0 < argumentos.peso_numberbatch < 1:
        raise ErrorDeUso("--peso-numberbatch debe estar entre 0 y 1 (sin incluir los extremos; "
                         "para usar solo fastText, --sin-numberbatch).")
    if argumentos.top < 1:
        raise ErrorDeUso("--top debe ser al menos 1.")
    if argumentos.factor_critico < 1:
        raise ErrorDeUso("--factor-critico debe ser al menos 1 (las críticas no pueden pesar menos).")
    if argumentos.llm_asociaciones < 1 or argumentos.llm_puentes < 1:
        raise ErrorDeUso("--llm-asociaciones y --llm-puentes deben ser al menos 1.")
    if min(argumentos.peso_humanas, argumentos.peso_llm, argumentos.peso_puentes) < 0:
        raise ErrorDeUso("--peso-humanas, --peso-llm y --peso-puentes no pueden ser negativos.")


# ---------------------------------------------------------------------------
# Conversión de palabras a vectores
# ---------------------------------------------------------------------------

def vectorizar_entrada(entrada: Entrada, espacio: EspacioSemantico):
    """Convierte los tres grupos de palabras en `GrupoDePalabras` con sus vectores.

    Si alguna palabra no está en el modelo, se informa de todas a la vez.
    """
    grupos = {"objetivo": entrada.objetivo, "evitar": entrada.evitar, "criticas": entrada.criticas}

    desconocidas = [palabra for palabras in grupos.values() for palabra in palabras
                    if not espacio.conoce(palabra)]
    if desconocidas:
        raise ErrorDeUso(
            f"Palabras que no están en el modelo: {', '.join(desconocidas)}.\n"
            "Revisa la ortografía; si son muy poco frecuentes, prueba a crear el caché con más palabras "
            "(--rehacer-cache --filas-cache 2000000).")

    resultado = []
    for palabras in grupos.values():
        if palabras:
            vectores = espacio.vectores_de(palabras)
        else:
            vectores = np.empty((0, espacio.dimensiones), dtype=np.float32)
        resultado.append(GrupoDePalabras(palabras, vectores))
    return resultado  # objetivos, evitar, críticas


def crear_asociaciones(argumentos: argparse.Namespace, directorio_cache: Path) -> Asociaciones:
    """Prepara las fuentes de asociación que el usuario haya pedido (puede no haber ninguna)."""
    humanas = AsociacionesHumanas.desde_csv(Path(argumentos.swow)) if argumentos.swow else None
    llm = None
    if argumentos.llm:
        llm = AsociacionesLlm(directorio_cache, argumentos.llm_modelo, argumentos.llm_asociaciones,
                              argumentos.llm_puentes)
    return Asociaciones(humanas, llm, argumentos.peso_humanas, argumentos.peso_llm, argumentos.peso_puentes)


def describir_asociaciones(asociaciones: Asociaciones) -> str:
    fuentes = []
    if asociaciones.humanas is not None:
        fuentes.append("personas (SWOW)")
    if asociaciones.llm is not None:
        fuentes.append(f"modelo de lenguaje ({asociaciones.llm.modelo})"
                       + (" con puentes entre objetivos" if asociaciones.usa_puentes else ""))
    return " + ".join(fuentes) if fuentes else "ninguna (solo vectores)"


# ---------------------------------------------------------------------------
# Presentación de resultados
# ---------------------------------------------------------------------------

def imprimir_tabla(cabecera: list[str], filas: list[list[str]]) -> None:
    """Imprime una tabla de texto con las columnas alineadas a la izquierda."""
    anchos = [max(len(cabecera[i]), *(len(fila[i]) for fila in filas)) for i in range(len(cabecera))]
    formato = "  ".join(f"{{:<{ancho}}}" for ancho in anchos)
    print(formato.format(*cabecera).rstrip())
    print(formato.format(*("-" * ancho for ancho in anchos)).rstrip())
    for fila in filas:
        print(formato.format(*fila).rstrip())


def descripcion_del_peligro(resultado: Resultado) -> str:
    if resultado.palabra_peligrosa is None:
        return "-"
    etiqueta = " [CRÍTICA]" if resultado.peligrosa_es_critica else ""
    return f"{resultado.palabra_peligrosa} ({resultado.similitud_peligrosa:.2f}){etiqueta}"


def imprimir_resultados(resultados: list[Resultado]) -> None:
    if not resultados:
        print("Ninguna candidata cumple las condiciones. Prueba a bajar --margen-minimo.")
        return

    filas = []
    for posicion, resultado in enumerate(resultados, start=1):
        filas.append([
            str(posicion),
            resultado.palabra,
            str(resultado.cantidad_cubiertos),
            ", ".join(resultado.objetivos_cubiertos),
            f"{resultado.puntuacion:.3f}",
            f"{resultado.cercania:.2f}",
            f"{resultado.riesgo:.2f}",
            descripcion_del_peligro(resultado),
        ])
    imprimir_tabla(["#", "candidata", "cubre", "objetivos cubiertos", "puntuación",
                    "cercanía", "riesgo", "palabra más peligrosa (similitud)"], filas)


def imprimir_plan(plan: Plan, cantidad_objetivos: int) -> None:
    cubiertos = cantidad_objetivos - len(plan.sin_cubrir)
    tamanos = " + ".join(str(turno.pista.cantidad_cubiertos) for turno in plan.turnos)
    print(f"Plan de juego: {len(plan.turnos)} pistas para {cubiertos} de {cantidad_objetivos} objetivos "
          f"({tamanos or '-'}). Orden: de la pista más segura a la menos segura.\n")

    filas = []
    for numero, turno in enumerate(plan.turnos, start=1):
        pista = turno.pista
        simulacion = f"{turno.aciertos_simulados} de {pista.cantidad_cubiertos}"
        if turno.primer_error is not None and turno.aciertos_simulados < pista.cantidad_cubiertos:
            simulacion += f" (falla: {turno.primer_error} {turno.similitud_del_error:.2f})"
        filas.append([
            str(numero),
            pista.palabra,
            ", ".join(pista.objetivos_cubiertos),
            f"{pista.cercania:.2f}",
            f"{pista.riesgo:.2f}",
            descripcion_del_peligro(pista),
            simulacion,
            ", ".join(turno.alternativas) or "-",
        ])
    if filas:
        imprimir_tabla(["turno", "pista", "objetivos que cubre", "cercanía", "riesgo",
                        "palabra más peligrosa (similitud)", "simulación", "pistas alternativas"], filas)

    if plan.sin_cubrir:
        print(f"\nSin pista segura: {', '.join(plan.sin_cubrir)}. "
              "Prueba a bajar --margen-minimo, o usa --llm.")


def imprimir_verificacion(pista: str, objetivos: GrupoDePalabras, evitar: GrupoDePalabras,
                          criticas: GrupoDePalabras, espacio: EspacioSemantico,
                          asociaciones: Asociaciones) -> None:
    if not espacio.conoce(pista):
        raise ErrorDeUso(f'La palabra "{pista}" no está en el modelo.')
    vector_pista = espacio.vectores_de([pista])[0]

    bono_por_palabra: dict[str, float] = {}
    if asociaciones.activas:
        palabras_de_entrada = objetivos.palabras + evitar.palabras + criticas.palabras
        bono = asociaciones.bono(palabras_de_entrada, IndiceDeCandidatas([pista]))[0]
        bono_por_palabra = dict(zip(palabras_de_entrada, bono.tolist()))

    ordenadas = ordenar_por_similitud(vector_pista, objetivos, evitar, criticas, bono_por_palabra)
    filas = [[str(i), p.palabra, p.categoria, f"{p.similitud:.3f}"] for i, p in enumerate(ordenadas, start=1)]

    print(f'Orden en que alguien elegiría las palabras guiándose solo por la pista "{pista}":\n')
    imprimir_tabla(["#", "palabra", "categoría", "similitud"], filas)

    acertadas = objetivos_antes_del_primer_error(ordenadas)
    print(f"\nObjetivos seguidos antes de la primera palabra que no es objetivo: "
          f"{acertadas} de {len(objetivos.palabras)}.")
    if acertadas < len(ordenadas):
        primera_equivocada = ordenadas[acertadas]
        print(f'Primera palabra equivocada: "{primera_equivocada.palabra}" ({primera_equivocada.categoria}).')


# ---------------------------------------------------------------------------
# Programa principal
# ---------------------------------------------------------------------------

def avisar_si_objetivos_poco_relacionados(objetivos: GrupoDePalabras,
                                          bono_entre_objetivos: np.ndarray | None = None) -> None:
    """Avisa cuando los objetivos tienen poco que ver entre sí.

    En ese caso casi ninguna palabra puede acercarse a varios a la vez, y los
    resultados cubrirán pocos objetivos con poca fuerza: no es un fallo del modelo.
    `bono_entre_objetivos` (opcional) añade las asociaciones entre los propios objetivos.
    """
    cantidad = len(objetivos.palabras)
    if cantidad < 2:
        return

    similitudes = objetivos.vectores @ objetivos.vectores.T
    if bono_entre_objetivos is not None:
        # El bono del modelo de lenguaje no es simétrico: se toma el mayor de los dos sentidos.
        similitudes = similitudes + np.maximum(bono_entre_objetivos, bono_entre_objetivos.T)
    parejas = [(similitudes[i, j], objetivos.palabras[i], objetivos.palabras[j])
               for i in range(cantidad) for j in range(i + 1, cantidad)]
    similitud_media = sum(similitud for similitud, _, _ in parejas) / len(parejas)
    if similitud_media >= SIMILITUD_MEDIA_MINIMA_ENTRE_OBJETIVOS:
        return

    similitud_menor, palabra_a, palabra_b = min(parejas)
    print(f"Aviso: los objetivos están poco relacionados entre sí (similitud media {similitud_media:.2f}; "
          f"la menor, {palabra_a}-{palabra_b}: {similitud_menor:.2f}).\n"
          "       Es difícil que una palabra se acerque a varios a la vez; las candidatas que cubran "
          "varios tendrán poca cercanía.\n")


def ejecutar(argumentos: argparse.Namespace) -> None:
    validar_parametros(argumentos)
    entrada = construir_entrada(argumentos)

    embeddings = Embeddings(argumentos.cache_dir, argumentos.filas_cache, argumentos.rehacer_cache)
    vocabulario = cargar_o_construir_vocabulario(embeddings, argumentos.tamano_vocabulario,
                                                 argumentos.rehacer_cache, argumentos.zipf_minimo)

    numberbatch = None
    if not argumentos.sin_numberbatch:
        numberbatch = Numberbatch(embeddings.directorio, argumentos.rehacer_cache)
    espacio = EspacioSemantico(embeddings, vocabulario, numberbatch, argumentos.peso_numberbatch)
    candidatas = GrupoDePalabras(espacio.palabras, espacio.vectores_candidatas)
    objetivos, evitar, criticas = vectorizar_entrada(entrada, espacio)

    asociaciones = crear_asociaciones(argumentos, embeddings.directorio)
    if asociaciones.activas:
        asociaciones.preparar(entrada.objetivo + entrada.evitar + entrada.criticas, entrada.objetivo)
        indice_de_candidatas = IndiceDeCandidatas(candidatas.palabras)
        for grupo in (objetivos, evitar, criticas):
            grupo.bono = asociaciones.bono(grupo.palabras, indice_de_candidatas)

    if argumentos.verificar:
        imprimir_verificacion(argumentos.verificar, objetivos, evitar, criticas, espacio, asociaciones)
        return

    parametros = Parametros(
        margen_minimo=argumentos.margen_minimo,
        tamano_maximo_subconjunto=argumentos.max_subconjunto,
        factor_critico=argumentos.factor_critico,
        suelo_de_ruido=argumentos.suelo_de_ruido,
        peso_cobertura=argumentos.peso_cobertura,
        peso_media=argumentos.peso_media,
        cantidad_resultados=argumentos.top,
    )
    print(f"Objetivo: {', '.join(entrada.objetivo)}")
    print(f"Evitar:   {', '.join(entrada.evitar) or '-'}")
    print(f"Críticas: {', '.join(entrada.criticas) or '-'}")
    print(f"Candidatas evaluadas: {len(candidatas.palabras):,} | margen mínimo: {parametros.margen_minimo} "
          f"| subconjunto máximo: {parametros.tamano_maximo_subconjunto}")
    if asociaciones.activas:
        print(f"Asociaciones adicionales: {describir_asociaciones(asociaciones)}")
    print()

    bono_entre_objetivos = None
    if asociaciones.activas:
        bono_entre_objetivos = asociaciones.bono(objetivos.palabras, IndiceDeCandidatas(objetivos.palabras))
    avisar_si_objetivos_poco_relacionados(objetivos, bono_entre_objetivos)

    if argumentos.plan:
        evaluacion = evaluar_candidatas(candidatas, objetivos, evitar, criticas, parametros.factor_critico)
        imprimir_plan(crear_plan(evaluacion, parametros, argumentos.tamano_ideal), len(objetivos.palabras))
        return
    imprimir_resultados(buscar(candidatas, objetivos, evitar, criticas, parametros))


def main() -> int:
    # Windows suele usar una codificación de consola que no admite todas las tildes.
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    try:
        ejecutar(crear_parser().parse_args())
    except (ErrorDeUso, ErrorDeLlm, ErrorDeAsociaciones) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
