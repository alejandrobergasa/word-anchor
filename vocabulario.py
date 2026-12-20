"""Construcción del vocabulario de candidatas: sustantivos y adjetivos comunes en español.

No se usa un etiquetador gramatical (una palabra suelta es ambigua); en su lugar
se parte de las palabras más frecuentes del modelo fastText y se
descartan las que claramente no son sustantivos o adjetivos comunes:
palabras funcionales, formas verbales, adverbios en -mente, plurales y
femeninos (para no repetir la misma palabra), nombres propios, palabras
inglesas y erratas (cualquier palabra que el diccionario de `simplemma` no
conozca). El resultado es una aproximación razonable, no perfecta.
"""

import re
from dataclasses import dataclass

import simplemma
from wordfreq import zipf_frequency

from embeddings import Embeddings
from texto import normalizar

TAMANO_POR_DEFECTO = 50_000
# Escala Zipf (logarítmica) de wordfreq: 3 = una vez por millón de palabras, 4 = diez veces.
# Con 3 se quedan palabras de uso corriente ("reino", "selva") y se descartan las raras ("cocuyo").
ZIPF_MINIMO_POR_DEFECTO = 3.0
# Se incrementa al cambiar los filtros, para invalidar los vocabularios guardados en caché.
VERSION_FILTROS = "v3"
LONGITUD_MINIMA = 3
# Para que una palabra pueda ser un infinitivo, su raíz verbal debe tener al
# menos esta longitud. Evita confundir "mar" (raíz "m" + "ando" = "mando") con un verbo.
LONGITUD_MINIMA_RAIZ_VERBAL = 3

# Solo letras minúsculas del español: sin números, guiones, símbolos ni mayúsculas.
PATRON_SOLO_LETRAS = re.compile(r"^[a-záéíóúüñ]+$")

# Una palabra se considera inglesa si en inglés es al menos esto más frecuente
# que en español (escala Zipf, logarítmica).
DIFERENCIA_ZIPF_INGLES = 1.0

# Una palabra es nombre propio si su versión con mayúscula inicial es, al menos,
# esta cantidad de veces más frecuente que la versión en minúsculas. Un factor
# alto evita descartar palabras comunes que también son nombres ("luna", "banco").
FACTOR_NOMBRE_PROPIO = 5

TERMINACIONES_PARTICIPIO = ("ado", "ido")

PALABRAS_FUNCIONALES = {
    # artículos, pronombres y determinantes
    "el", "la", "los", "las", "un", "una", "unos", "unas", "lo", "le", "les", "se", "me", "te",
    "nos", "os", "yo", "tu", "tus", "mi", "mis", "su", "sus", "ti", "usted", "ustedes",
    "nosotros", "nosotras", "vosotros", "vosotras", "ellos", "ellas", "ella", "ello",
    "este", "esta", "esto", "estos", "estas", "ese", "esa", "eso", "esos", "esas",
    "aquel", "aquella", "aquello", "aquellos", "aquellas", "mio", "mia", "tuyo", "tuya",
    "suyo", "suya", "nuestro", "nuestra", "nuestros", "nuestras", "vuestro", "vuestra",
    "alguien", "algo", "nada", "nadie", "alguno", "alguna", "algunos", "algunas", "ninguno",
    "ninguna", "otro", "otra", "otros", "otras", "mismo", "misma", "mismos", "mismas",
    "todo", "toda", "todos", "todas", "cada", "tal", "tales", "ambos", "varios", "varias",
    "mucho", "mucha", "muchos", "muchas", "poco", "poca", "pocos", "pocas", "demas",
    "cual", "cuales", "quien", "quienes", "cuyo", "cuya", "cualquier", "cualquiera",
    # preposiciones y conjunciones
    "ante", "bajo", "con", "contra", "de", "del", "desde", "durante", "entre", "hacia",
    "hasta", "para", "por", "segun", "sin", "sobre", "tras", "mediante", "al",
    "que", "como", "cuando", "donde", "porque", "pues", "pero", "aunque", "sino", "ni",
    "mientras", "cuanto", "cuanta", "cuantos", "cuantas", "si", "ya", "y", "o", "u", "e",
    # adverbios frecuentes
    "no", "muy", "mas", "menos", "tan", "tanto", "tanta", "tantos", "tantas", "casi",
    "asi", "aqui", "ahi", "alli", "alla", "aca", "ahora", "antes", "despues", "luego",
    "siempre", "nunca", "jamas", "tambien", "tampoco", "ademas", "incluso", "quizas",
    "acaso", "solo", "solamente", "aun", "todavia", "entonces", "bien", "mal", "hoy",
    "ayer", "cerca", "lejos", "dentro", "fuera", "encima", "debajo", "delante", "detras",
    "apenas", "bastante", "demasiado", "demasiada", "junto", "mejor", "peor", "menor", "mayor",
    # números
    "dos", "tres", "cuatro", "cinco", "seis", "siete", "ocho", "nueve", "diez", "once",
    "doce", "trece", "catorce", "quince", "veinte", "treinta", "cuarenta", "cincuenta",
    "sesenta", "setenta", "ochenta", "noventa", "cien", "ciento", "mil", "primero",
    "primera", "segundo", "segunda", "tercero", "tercera", "ultimo", "ultima",
    # verbos auxiliares y muy irregulares que el lematizador no siempre reconoce
    "ser", "estar", "haber", "hay", "ido", "sido", "estado", "habido", "ver", "dar", "ir",
}
PALABRAS_FUNCIONALES_NORMALIZADAS = {normalizar(p) for p in PALABRAS_FUNCIONALES}


@dataclass
class Vocabulario:
    """Palabras candidatas y su posición en el modelo de embeddings (listas paralelas)."""

    palabras: list[str]
    posiciones: list[int]


def _es_participio(palabra: str) -> bool:
    """Los participios masculinos singulares ("cansado", "cerrado") funcionan como
    adjetivos: se conservan. Sus plurales y femeninos se descartan como derivados."""
    return palabra.endswith(TERMINACIONES_PARTICIPIO)


def _es_forma_verbal(palabra: str) -> bool:
    """Detecta formas verbales conjugadas, infinitivos y adverbios en -mente."""
    if palabra.endswith("mente") and len(palabra) > 6:
        return True  # "rápidamente"

    lema = simplemma.lemmatize(palabra, lang="es")
    if lema != palabra and lema.endswith(("ar", "er", "ir")):
        return not _es_participio(palabra)  # "hace" -> "hacer"

    if palabra.endswith(("ar", "er", "ir")):
        # Un infinitivo ("cantar") tiene un gerundio ("cantando") que el diccionario
        # conoce. Así se distingue de sustantivos como "lugar" o "mujer", cuyo
        # "gerundio" inventado ("lugando") no existe.
        raiz_verbal = palabra[:-2]
        if len(raiz_verbal) < LONGITUD_MINIMA_RAIZ_VERBAL:
            return False
        terminacion_gerundio = "ando" if palabra.endswith("ar") else "iendo"
        gerundio = raiz_verbal + terminacion_gerundio
        return simplemma.is_known(gerundio, lang="es")
    return False


def _es_plural_o_femenino(palabra: str) -> bool:
    """Formas derivadas ("playas", "estrellada") cuyo lema es otra palabra: se descartan
    para no repetir la misma palabra en los resultados."""
    lema = simplemma.lemmatize(palabra, lang="es")
    return lema != palabra and not lema.endswith(("ar", "er", "ir"))


def _es_nombre_propio(palabra: str, embeddings: Embeddings) -> bool:
    """Es nombre propio si su versión con mayúscula inicial ("Madrid") es mucho más
    frecuente en fastText que la versión en minúsculas ("madrid").

    Las posiciones del modelo van de más a menos frecuente, así que una posición
    más baja significa más frecuencia."""
    posicion_minuscula = embeddings.posicion_exacta(palabra)
    posicion_capitalizada = embeddings.posicion_exacta(palabra.capitalize())
    if posicion_capitalizada is None:
        return False
    if posicion_minuscula is None:
        return True
    return posicion_minuscula >= FACTOR_NOMBRE_PROPIO * posicion_capitalizada


def _es_palabra_inglesa(palabra: str) -> bool:
    return (zipf_frequency(palabra, "en") - zipf_frequency(palabra, "es")) >= DIFERENCIA_ZIPF_INGLES


def _es_errata_de_tildes(palabra: str, posicion: int, embeddings: Embeddings) -> bool:
    """"cancion" es una errata si "canción" existe y es más frecuente."""
    posicion_preferida = embeddings.posicion_mas_frecuente_sin_tildes(palabra)
    return posicion_preferida is not None and posicion_preferida < posicion


def es_candidata_valida(palabra: str, embeddings: Embeddings,
                        zipf_minimo: float = ZIPF_MINIMO_POR_DEFECTO) -> int | None:
    """Devuelve la posición de la palabra en el modelo si es una candidata válida;
    en caso contrario, None. Las comprobaciones baratas van primero."""
    if len(palabra) < LONGITUD_MINIMA or not PATRON_SOLO_LETRAS.match(palabra):
        return None
    if normalizar(palabra) in PALABRAS_FUNCIONALES_NORMALIZADAS:
        return None
    if zipf_frequency(palabra, "es") < zipf_minimo:
        return None  # palabra demasiado rara para usarla como pista
    if not simplemma.is_known(palabra, lang="es"):
        return None  # erratas, siglas, palabras extranjeras, etc.

    posicion = embeddings.posicion_exacta(palabra)
    if posicion is None:
        return None  # no tenemos su vector

    if _es_errata_de_tildes(palabra, posicion, embeddings):
        return None
    if _es_nombre_propio(palabra, embeddings) or _es_palabra_inglesa(palabra):
        return None
    if _es_forma_verbal(palabra) or _es_plural_o_femenino(palabra):
        return None
    return posicion


def construir_vocabulario(embeddings: Embeddings, tamano: int = TAMANO_POR_DEFECTO,
                          zipf_minimo: float = ZIPF_MINIMO_POR_DEFECTO) -> Vocabulario:
    """Recorre las palabras de fastText (de más a menos frecuentes) y se queda con las
    primeras `tamano` que superan todos los filtros."""
    palabras: list[str] = []
    posiciones: list[int] = []

    for palabra in embeddings.palabras:
        posicion = es_candidata_valida(palabra, embeddings, zipf_minimo)
        if posicion is None:
            continue
        palabras.append(palabra)
        posiciones.append(posicion)
        if len(palabras) == tamano:
            break

    return Vocabulario(palabras, posiciones)


def cargar_o_construir_vocabulario(embeddings: Embeddings, tamano: int = TAMANO_POR_DEFECTO,
                                   reconstruir: bool = False,
                                   zipf_minimo: float = ZIPF_MINIMO_POR_DEFECTO) -> Vocabulario:
    """Como `construir_vocabulario`, pero guarda el resultado en el caché para que
    las siguientes ejecuciones no tengan que volver a aplicar todos los filtros."""
    ruta = embeddings.directorio / f"vocabulario_{VERSION_FILTROS}_{tamano}_zipf{zipf_minimo:g}.txt"

    if ruta.exists() and not reconstruir:
        palabras = ruta.read_text(encoding="utf-8").split("\n")
        posiciones = [embeddings.posicion_exacta(palabra) for palabra in palabras]
        return Vocabulario(palabras, posiciones)

    vocabulario = construir_vocabulario(embeddings, tamano, zipf_minimo)
    ruta.write_text("\n".join(vocabulario.palabras), encoding="utf-8")
    return vocabulario
