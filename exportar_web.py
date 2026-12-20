"""Genera el archivo de vectores que usa la versión web (web/datos/vectores.bin).

La web no puede cargar fastText y Numberbatch enteros (~1,2 GB), así que este script
usa el caché local de los modelos para exportar solo lo que hace falta:

  * las palabras candidatas (las mismas ~10.500 que usa `puente.py` por defecto) y
  * las palabras más frecuentes de fastText (por defecto 30.000), para poder escribirlas
    en el tablero,

con sus vectores YA COMBINADOS (fastText + Numberbatch) y CORREGIDOS exactamente como los
usa `EspacioSemantico` (`vectores_candidatas` para las candidatas y `vectores_de` para el
resto). Así el navegador solo tiene que hacer productos escalares.

Formato del archivo (little endian):

    "WAV1"                      4 bytes
    longitud de la cabecera     uint32
    cabecera                    JSON en UTF-8 (palabras, raíces, flags, parámetros)
    relleno                     hasta múltiplo de 4
    escalas                     float32 × n            (una por palabra)
    vectores                    int8 × n × dimensiones (vector ≈ int8 × escala)

Flags de cada palabra (bits):
    1  candidata (se puede proponer como pista)
    2  es la forma que se elige al buscar ignorando tildes ("lapiz" -> "lápiz")
    4  tiene vector de Numberbatch

Con --referencia también guarda en tests/referencia_planes.json los planes, las búsquedas y
las verificaciones de los ejemplos calculados en Python con los vectores sin cuantizar,
para que `tests/test_port_web.mjs` compruebe que el port a JavaScript da lo mismo.

Uso:
    python exportar_web.py --referencia
"""

import argparse
import json
import struct
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

from buscador import GrupoDePalabras, Parametros, buscar, evaluar_candidatas
from embeddings import FILAS_POR_DEFECTO, Embeddings
from espacio import PESO_NUMBERBATCH_POR_DEFECTO, EspacioSemantico
from numberbatch import Numberbatch
from planificador import TAMANO_IDEAL_POR_DEFECTO, crear_plan
from texto import normalizar, raiz
from verificacion import ordenar_por_similitud
from vocabulario import PATRON_SOLO_LETRAS, TAMANO_POR_DEFECTO, ZIPF_MINIMO_POR_DEFECTO, \
    cargar_o_construir_vocabulario

CARPETA = Path(__file__).parent
RUTA_SALIDA_POR_DEFECTO = CARPETA / "web" / "datos" / "vectores.bin"
RUTA_REFERENCIA = CARPETA / "tests" / "referencia_planes.json"
EJEMPLOS_DE_REFERENCIA = ["partida_01", "partida_02", "partida_03", "partida_04", "partida_05",
                          "ejemplo_codigo_secreto"]
FRECUENTES_POR_DEFECTO = 30_000
# Palabras que se exportan siempre, aunque no estén entre las más frecuentes (una por línea).
RUTA_PALABRAS_EXTRA = CARPETA / "web" / "palabras_extra.txt"
FORMATO = 1

FLAG_CANDIDATA = 1
FLAG_PRINCIPAL_SIN_TILDES = 2
FLAG_NUMBERBATCH = 4


def avisar(mensaje: str) -> None:
    print(mensaje, file=sys.stderr, flush=True)


def palabras_frecuentes(embeddings: Embeddings, cantidad: int) -> list[str]:
    """Las `cantidad` palabras más frecuentes de fastText escritas solo con letras minúsculas."""
    resultado = []
    for palabra in embeddings.palabras:
        if PATRON_SOLO_LETRAS.match(palabra) and embeddings.posicion_exacta(palabra) is not None:
            resultado.append(palabra)
            if len(resultado) == cantidad:
                break
    return resultado


def cuantizar(vectores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """int8 con una escala por fila: vector ≈ enteros * escala."""
    maximos = np.abs(vectores).max(axis=1)
    escalas = (np.maximum(maximos, 1e-12) / 127.0).astype(np.float32)
    enteros = np.clip(np.rint(vectores / escalas[:, None]), -127, 127).astype(np.int8)
    return enteros, escalas


def palabras_extra(embeddings: Embeddings) -> set[str]:
    """Las palabras de los ejemplos y de web/palabras_extra.txt (con su forma en el modelo)."""
    textos = []
    for ruta in sorted((CARPETA / "ejemplos").glob("*.json")):
        textos += [p for lista in json.loads(ruta.read_text(encoding="utf-8")).values() for p in lista]
    if RUTA_PALABRAS_EXTRA.exists():
        textos += [linea.strip() for linea in RUTA_PALABRAS_EXTRA.read_text(encoding="utf-8").splitlines()
                   if linea.strip() and not linea.startswith("#")]
    resultado = set()
    for texto in textos:
        posicion = embeddings.posicion(texto)
        if posicion is None:
            avisar(f"Aviso: \"{texto}\" no está en fastText; no se exporta.")
        else:
            resultado.add(embeddings.palabras[posicion])
    return resultado


def exportar(espacio: EspacioSemantico, embeddings: Embeddings, numberbatch: Numberbatch | None,
             frecuentes: int, ruta: Path, parametros_modelo: dict) -> np.ndarray:
    candidatas = set(espacio.palabras)
    palabras = set(palabras_frecuentes(embeddings, frecuentes)) | candidatas | palabras_extra(embeddings)
    # Orden de frecuencia de fastText (como el índice sin tildes de `Embeddings`).
    palabras = sorted(palabras, key=lambda p: embeddings.posicion_exacta(p))
    avisar(f"Exportando {len(palabras):,} palabras ({len(candidatas):,} candidatas)...")

    vectores = np.empty((len(palabras), espacio.dimensiones), dtype=np.float32)
    for inicio in range(0, len(palabras), 2000):
        bloque = palabras[inicio:inicio + 2000]
        vectores[inicio:inicio + len(bloque)] = espacio.vectores_de(bloque)

    # Las candidatas deben coincidir con `vectores_candidatas` (es el mismo cálculo).
    fila_de = {p: i for i, p in enumerate(palabras)}
    filas_candidatas = [fila_de[p] for p in espacio.palabras]
    diferencia = np.abs(vectores[filas_candidatas] - espacio.vectores_candidatas).max()
    if diferencia > 1e-4:
        raise RuntimeError(f"Los vectores de las candidatas no coinciden ({diferencia}).")

    flags = []
    for palabra in palabras:
        flag = 0
        if palabra in candidatas:
            flag |= FLAG_CANDIDATA
        if embeddings.posicion_mas_frecuente_sin_tildes(palabra) == embeddings.posicion_exacta(palabra):
            flag |= FLAG_PRINCIPAL_SIN_TILDES
        if numberbatch is not None and numberbatch.posicion(palabra) is not None:
            flag |= FLAG_NUMBERBATCH
        flags.append(flag)

    enteros, escalas = cuantizar(vectores)
    cabecera = {
        "formato": FORMATO,
        "n": len(palabras),
        "dimensiones": int(espacio.dimensiones),
        "modelo": parametros_modelo,
        "palabras": palabras,
        "raices": [raiz(p) for p in palabras],
        "flags": flags,
    }
    datos_cabecera = json.dumps(cabecera, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    relleno = (-(8 + len(datos_cabecera))) % 4

    ruta.parent.mkdir(parents=True, exist_ok=True)
    with open(ruta, "wb") as archivo:
        archivo.write(b"WAV1")
        archivo.write(struct.pack("<I", len(datos_cabecera)))
        archivo.write(datos_cabecera)
        archivo.write(b" " * relleno)
        archivo.write(escalas.astype("<f4").tobytes())
        archivo.write(enteros.tobytes())

    tamano = ruta.stat().st_size / 1e6
    error = np.abs((enteros * escalas[:, None]) - vectores).max()
    avisar(f"Guardado {ruta} ({tamano:.1f} MB, error máximo por componente {error:.5f}).")
    return vectores


# ---------------------------------------------------------------------------
# Referencia para el test del port a JavaScript
# ---------------------------------------------------------------------------

def _resultado_a_dict(resultado) -> dict:
    datos = asdict(resultado)
    return {clave: (round(valor, 6) if isinstance(valor, float) else valor) for clave, valor in datos.items()}


def generar_referencia(espacio: EspacioSemantico, ruta: Path) -> None:
    from puente import quitar_repetidas  # mismo tratamiento de la entrada que la línea de comandos

    parametros = Parametros()
    candidatas = GrupoDePalabras(espacio.palabras, espacio.vectores_candidatas)
    casos = []
    for nombre in EJEMPLOS_DE_REFERENCIA:
        entrada = json.loads((CARPETA / "ejemplos" / f"{nombre}.json").read_text(encoding="utf-8"))
        grupos = [quitar_repetidas(entrada.get(clave, [])) for clave in ("objetivo", "evitar", "criticas")]
        objetivos, evitar, criticas = [
            GrupoDePalabras(p, espacio.vectores_de(p) if p else np.empty((0, espacio.dimensiones), np.float32))
            for p in grupos]

        evaluacion = evaluar_candidatas(candidatas, objetivos, evitar, criticas, parametros.factor_critico)
        plan = crear_plan(evaluacion, parametros, TAMANO_IDEAL_POR_DEFECTO)
        busqueda = buscar(candidatas, objetivos, evitar, criticas, parametros)

        verificaciones = []
        for turno in plan.turnos:
            vector_pista = espacio.vectores_de([turno.pista.palabra])[0]
            ordenadas = ordenar_por_similitud(vector_pista, objetivos, evitar, criticas)
            verificaciones.append({
                "pista": turno.pista.palabra,
                "orden": [[p.palabra, p.categoria, round(p.similitud, 6)] for p in ordenadas],
            })

        casos.append({
            "nombre": nombre,
            "objetivo": grupos[0], "evitar": grupos[1], "criticas": grupos[2],
            "plan": {
                "turnos": [{
                    "pista": _resultado_a_dict(turno.pista),
                    "alternativas": turno.alternativas,
                    "aciertos_simulados": turno.aciertos_simulados,
                    "primer_error": turno.primer_error,
                    "similitud_del_error": round(turno.similitud_del_error, 6),
                } for turno in plan.turnos],
                "sin_cubrir": plan.sin_cubrir,
            },
            "busqueda": [_resultado_a_dict(r) for r in busqueda],
            "verificaciones": verificaciones,
        })
        avisar(f"  {nombre}: {len(plan.turnos)} pistas "
               f"({', '.join(t.pista.palabra for t in plan.turnos)})")

    parametros_dict = asdict(parametros) | {"tamano_ideal": TAMANO_IDEAL_POR_DEFECTO}
    ruta.write_text(json.dumps({"parametros": parametros_dict, "casos": casos}, ensure_ascii=False, indent=1),
                    encoding="utf-8")
    avisar(f"Referencia guardada en {ruta}.")


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--salida", type=Path, default=RUTA_SALIDA_POR_DEFECTO)
    parser.add_argument("--frecuentes", type=int, default=FRECUENTES_POR_DEFECTO,
                        help="Palabras más frecuentes que se exportan además de las candidatas.")
    parser.add_argument("--referencia", action="store_true",
                        help="Genera también tests/referencia_planes.json (planes de los ejemplos en Python).")
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--filas-cache", type=int, default=FILAS_POR_DEFECTO)
    parser.add_argument("--tamano-vocabulario", type=int, default=TAMANO_POR_DEFECTO)
    parser.add_argument("--zipf-minimo", type=float, default=ZIPF_MINIMO_POR_DEFECTO)
    parser.add_argument("--peso-numberbatch", type=float, default=PESO_NUMBERBATCH_POR_DEFECTO)
    argumentos = parser.parse_args()

    embeddings = Embeddings(argumentos.cache_dir, argumentos.filas_cache)
    vocabulario = cargar_o_construir_vocabulario(embeddings, argumentos.tamano_vocabulario,
                                                 zipf_minimo=argumentos.zipf_minimo)
    numberbatch = Numberbatch(embeddings.directorio)
    espacio = EspacioSemantico(embeddings, vocabulario, numberbatch, argumentos.peso_numberbatch)

    parametros_modelo = {
        "peso_numberbatch": argumentos.peso_numberbatch,
        "zipf_minimo": argumentos.zipf_minimo,
        "tamano_vocabulario": argumentos.tamano_vocabulario,
        "filas_cache": argumentos.filas_cache,
        "frecuentes": argumentos.frecuentes,
    }
    exportar(espacio, embeddings, numberbatch, argumentos.frecuentes, argumentos.salida, parametros_modelo)
    if argumentos.referencia:
        generar_referencia(espacio, RUTA_REFERENCIA)
    return 0


if __name__ == "__main__":
    sys.exit(main())
