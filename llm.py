"""Asociaciones de palabras generadas por un modelo de lenguaje (DeepSeek).

Los vectores de fastText solo conocen qué palabras aparecen juntas en textos, y
se les escapa el conocimiento cultural ("oso" -> "miel" por Winnie the Pooh,
"luna" -> "miel" por "luna de miel"). Un modelo de lenguaje sí lo conoce, así
que se le pide lo mismo que a los voluntarios de un experimento de asociación
libre: las palabras que le vienen a la cabeza, de más a menos fuertes.

Hay una pregunta por cada palabra de entrada ("asociaciones") y otra por cada pareja de
objetivos ("puentes": palabras que conectan las dos, aunque sea por motivos distintos,
como "amor" entre "luna" y "oso" por "luna de miel" y "oso amoroso"). Las respuestas se
guardan en disco, así que repetir una consulta no vuelve a gastar llamadas a la API.

La clave de la API se lee de la variable de entorno DEEPSEEK_API_KEY; nunca se
guarda en archivos.
"""

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

URL_API = "https://api.deepseek.com/chat/completions"
MODELO_POR_DEFECTO = "deepseek-flash"
VARIABLE_CLAVE_API = "DEEPSEEK_API_KEY"
ASOCIACIONES_POR_DEFECTO = 40
PUENTES_POR_DEFECTO = 50

# Se incluye en el nombre del caché: al cambiar el texto de una pregunta hay que subir su versión.
VERSION_PREGUNTA_ASOCIACIONES = 1
VERSION_PREGUNTA_PUENTES = 3

INTENTOS_POR_CONSULTA = 3
SEGUNDOS_DE_ESPERA_ENTRE_INTENTOS = 3
SEGUNDOS_LIMITE_POR_LLAMADA = 90
LLAMADAS_SIMULTANEAS = 6

PREGUNTA_ASOCIACIONES = """Eres un participante en un experimento de asociación libre de palabras en español.

Palabra estímulo: «{palabra}»

Escribe las {cantidad} palabras que la gente asocia con más fuerza a esta palabra, de la más
fuerte a la más débil. Incluye todo tipo de asociaciones: significado, partes, usos, lugares,
cosas que suelen ir juntas, personajes y cuentos, películas, canciones, refranes y expresiones
hechas (por ejemplo, "luna" -> "miel" por "luna de miel").

Reglas:
- Una sola palabra por asociación, sin espacios.
- Sustantivos y adjetivos comunes, en singular (el adjetivo en masculino singular).
- Sin nombres propios, sin verbos conjugados y sin repetir la palabra estímulo ni sus derivadas.

Responde solo con un JSON de esta forma: {{"asociaciones": ["palabra1", "palabra2", ...]}}"""

PREGUNTA_PUENTES = """Eres un experto en juegos de palabras y asociaciones en español.

Palabras: «{primera}» y «{segunda}»

Busca palabras puente: palabras que la gente asocia con las dos, aunque sea por motivos
distintos para cada una. Sigue estos pasos:
1. Piensa en todo lo que evoca cada palabra: sus sentidos, expresiones hechas (por ejemplo
   "luna de miel", "oso de peluche"), cuentos, canciones, películas, símbolos y lugares.
   Incluye usos figurados y asociaciones indirectas, y también las emociones, valores e ideas
   abstractas que despierta (amistad, miedo, ternura, soledad, libertad...), no solo cosas concretas.
2. Busca las palabras que aparecen en las evocaciones de ambas, o que conectan una evocación
   de la primera con una de la segunda (por ejemplo, "rey" y "ajedrez" -> "torre", "reina",
   "jaque", "tablero"). Los conceptos abstractos y las emociones compartidas cuentan como puentes.
3. Ordénalas de la mejor conexión a la peor.

Reglas:
- Una sola palabra por evocación y por puente, sin espacios.
- Sustantivos y adjetivos comunes, en singular (el adjetivo en masculino singular).
- Sin nombres propios, sin verbos conjugados y sin repetir ninguna de las dos palabras ni sus derivadas.
- Entre 15 y 20 evocaciones por palabra y {cantidad} puentes.

Responde solo con un JSON de esta forma:
{{"evocaciones_primera": [...], "evocaciones_segunda": [...], "puentes": ["palabra1", "palabra2", ...]}}"""

# Clave del JSON de respuesta que contiene la lista final de palabras, según la pregunta.
CLAVE_RESPUESTA_ASOCIACIONES = "asociaciones"
CLAVE_RESPUESTA_PUENTES = "puentes"


@dataclass
class Pregunta:
    texto: str
    clave_de_respuesta: str


class ErrorDeLlm(Exception):
    """No se pudo obtener la respuesta del modelo de lenguaje."""


def clave_api_desde_entorno() -> str | None:
    return os.environ.get(VARIABLE_CLAVE_API) or None


class AsociacionesLlm:
    """Pregunta al modelo de lenguaje por asociaciones y puentes entre palabras y los guarda en disco."""

    def __init__(self, directorio_cache: Path, modelo: str = MODELO_POR_DEFECTO,
                 cantidad: int = ASOCIACIONES_POR_DEFECTO, cantidad_puentes: int = PUENTES_POR_DEFECTO,
                 clave_api: str | None = None):
        self.directorio = directorio_cache / "llm"
        self.modelo = modelo
        self.cantidad = cantidad
        self.cantidad_puentes = cantidad_puentes
        self._clave_api = clave_api or clave_api_desde_entorno()

    def asociaciones_de(self, palabras: list[str]) -> dict[str, list[str]]:
        """Para cada palabra, sus asociaciones de más a menos fuerte."""
        preguntas = {
            self._nombre_asociaciones(palabra): Pregunta(
                PREGUNTA_ASOCIACIONES.format(palabra=palabra, cantidad=self.cantidad),
                CLAVE_RESPUESTA_ASOCIACIONES)
            for palabra in palabras
        }
        respuestas = self._consultar(preguntas)
        return {palabra: respuestas[self._nombre_asociaciones(palabra)] for palabra in palabras}

    def puentes_de(self, parejas: list[tuple[str, str]]) -> dict[tuple[str, str], list[str]]:
        """Para cada pareja de palabras, las palabras que mejor las conectan (de mejor a peor)."""
        preguntas = {
            self._nombre_puentes(pareja): Pregunta(
                PREGUNTA_PUENTES.format(primera=pareja[0], segunda=pareja[1], cantidad=self.cantidad_puentes),
                CLAVE_RESPUESTA_PUENTES)
            for pareja in parejas
        }
        respuestas = self._consultar(preguntas)
        return {pareja: respuestas[self._nombre_puentes(pareja)] for pareja in parejas}

    def _consultar(self, preguntas: dict[str, Pregunta]) -> dict[str, list[str]]:
        """Responde a cada pregunta (indexada por el nombre de su archivo de caché).

        Las que no estén en el caché se envían a la API en paralelo.
        """
        pendientes = {nombre: pregunta for nombre, pregunta in preguntas.items()
                      if self._leer_cache(nombre) is None}
        if pendientes:
            if not self._clave_api:
                raise ErrorDeLlm(
                    f"Falta la clave de la API. Define la variable de entorno {VARIABLE_CLAVE_API} "
                    f'(en PowerShell: $env:{VARIABLE_CLAVE_API} = "tu-clave").')
            with ThreadPoolExecutor(max_workers=LLAMADAS_SIMULTANEAS) as grupo:
                # list() fuerza a esperar a todas y propaga la primera excepción.
                list(grupo.map(self._preguntar_y_guardar, pendientes.keys(), pendientes.values()))
        return {nombre: self._leer_cache(nombre) or [] for nombre in preguntas}

    # -- caché en disco -------------------------------------------------------

    def _nombre_asociaciones(self, palabra: str) -> str:
        palabra_segura = urllib.parse.quote(palabra.strip().lower(), safe="")
        return f"{self.modelo}_p{VERSION_PREGUNTA_ASOCIACIONES}_{self.cantidad}_{palabra_segura}"

    def _nombre_puentes(self, pareja: tuple[str, str]) -> str:
        # El orden de la pareja no importa: "luna+oso" y "oso+luna" comparten archivo.
        primera, segunda = sorted(urllib.parse.quote(p.strip().lower(), safe="") for p in pareja)
        return (f"{self.modelo}_puentes_p{VERSION_PREGUNTA_PUENTES}_{self.cantidad_puentes}"
                f"_{primera}__{segunda}")

    def _ruta_cache(self, nombre: str) -> Path:
        return self.directorio / f"{nombre}.json"

    def _leer_cache(self, nombre: str) -> list[str] | None:
        ruta = self._ruta_cache(nombre)
        if not ruta.exists():
            return None
        return json.loads(ruta.read_text(encoding="utf-8"))

    def _guardar_cache(self, nombre: str, palabras: list[str]) -> None:
        self.directorio.mkdir(parents=True, exist_ok=True)
        ruta = self._ruta_cache(nombre)
        temporal = ruta.with_suffix(".tmp")
        temporal.write_text(json.dumps(palabras, ensure_ascii=False), encoding="utf-8")
        os.replace(temporal, ruta)

    # -- llamada a la API -----------------------------------------------------

    def _preguntar_y_guardar(self, nombre: str, pregunta: Pregunta) -> None:
        self._guardar_cache(nombre, self._preguntar_con_reintentos(nombre, pregunta))

    def _preguntar_con_reintentos(self, nombre: str, pregunta: Pregunta) -> list[str]:
        ultimo_error: Exception | None = None
        for intento in range(1, INTENTOS_POR_CONSULTA + 1):
            try:
                return self._preguntar(pregunta)
            except (urllib.error.URLError, TimeoutError, ErrorDeLlm) as error:
                ultimo_error = error
                if isinstance(error, urllib.error.HTTPError) and error.code in (401, 402, 403):
                    break  # clave inválida o sin saldo: reintentar no sirve
                time.sleep(SEGUNDOS_DE_ESPERA_ENTRE_INTENTOS * intento)
        raise ErrorDeLlm(f"No se pudo obtener la respuesta de «{urllib.parse.unquote(nombre)}»: {ultimo_error}")

    def _preguntar(self, pregunta: Pregunta) -> list[str]:
        cuerpo = {
            "model": self.modelo,
            "messages": [{"role": "user", "content": pregunta.texto}],
            "thinking": {"type": "disabled"},   # sin razonamiento: más rápido y barato
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "max_tokens": 2000,
        }
        peticion = urllib.request.Request(
            URL_API,
            data=json.dumps(cuerpo).encode("utf-8"),
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self._clave_api}"},
        )
        with urllib.request.urlopen(peticion, timeout=SEGUNDOS_LIMITE_POR_LLAMADA) as respuesta:
            datos = json.loads(respuesta.read().decode("utf-8"))

        contenido = datos["choices"][0]["message"]["content"]
        return self._interpretar_respuesta(contenido, pregunta.clave_de_respuesta)

    @staticmethod
    def _interpretar_respuesta(contenido: str, clave_de_respuesta: str) -> list[str]:
        try:
            palabras = json.loads(contenido)[clave_de_respuesta]
        except (json.JSONDecodeError, KeyError, TypeError) as error:
            raise ErrorDeLlm(f"respuesta con formato inesperado ({error})") from error

        limpias: list[str] = []
        for palabra in palabras:
            palabra_limpia = str(palabra).strip().lower()
            if palabra_limpia and " " not in palabra_limpia and palabra_limpia not in limpias:
                limpias.append(palabra_limpia)
        if not limpias:
            raise ErrorDeLlm("el modelo no devolvió ninguna palabra")
        return limpias

