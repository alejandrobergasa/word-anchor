"""Tests de las asociaciones adicionales (personas y modelo de lenguaje), sin red ni modelo descargado."""

import json
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock
from pathlib import Path

import numpy as np

from asociaciones import (Asociaciones, AsociacionesHumanas, ErrorDeAsociaciones, IndiceDeCandidatas)
from buscador import GrupoDePalabras, Parametros, buscar
from llm import AsociacionesLlm, ErrorDeLlm

CABECERA_SWOW = "participantID,age,gender,cue,R1,R2,R3\n"


def escribir_csv_swow(carpeta: Path, filas: list[str], cabecera: str = CABECERA_SWOW) -> Path:
    ruta = carpeta / "swow.csv"
    ruta.write_text(cabecera + "\n".join(filas) + "\n", encoding="utf-8")
    return ruta


class PruebasDeIndiceDeCandidatas(unittest.TestCase):

    def test_encuentra_sin_tildes_ni_mayusculas(self):
        indice = IndiceDeCandidatas(["lápiz", "abeja"])
        self.assertEqual(indice.posicion("LAPIZ"), 0)
        self.assertEqual(indice.posicion("Abeja"), 1)
        self.assertIsNone(indice.posicion("oso"))

    def test_el_lema_solo_se_prueba_si_se_pide(self):
        indice = IndiceDeCandidatas(["abeja"])
        self.assertIsNone(indice.posicion("abejas"))
        self.assertEqual(indice.posicion("abejas", probar_lema=True), 0)


class PruebasDeAsociacionesHumanas(unittest.TestCase):

    def test_fuerza_en_ambas_direcciones_e_ignora_palabras_desconocidas(self):
        with tempfile.TemporaryDirectory() as carpeta:
            ruta = escribir_csv_swow(Path(carpeta), [
                "1,20,F,oso,miel,peluche,Unknown word",
                "2,30,M,oso,miel,pardo,NA",
                "3,25,F,miel,abeja,dulce,oso",
            ])
            humanas = AsociacionesHumanas.desde_csv(ruta)

        candidatas = IndiceDeCandidatas(["miel", "peluche", "abeja", "tren"])
        fuerzas_de_oso = humanas.fuerzas("oso", candidatas)
        # "oso" recibió 4 respuestas válidas y 2 fueron "miel".
        self.assertAlmostEqual(fuerzas_de_oso[0], (2 / 4) ** 0.5, places=5)
        self.assertAlmostEqual(fuerzas_de_oso[1], (1 / 4) ** 0.5, places=5)
        self.assertEqual(fuerzas_de_oso[3], 0.0)

        # "oso" aparece como respuesta de "miel" (1 de 3): la asociación cuenta también al revés.
        fuerzas_de_abeja = humanas.fuerzas("oso", IndiceDeCandidatas(["abeja"]))
        self.assertEqual(fuerzas_de_abeja[0], 0.0)
        fuerzas_de_miel = humanas.fuerzas("miel", IndiceDeCandidatas(["oso"]))
        self.assertAlmostEqual(fuerzas_de_miel[0], max((1 / 3) ** 0.5, (2 / 4) ** 0.5), places=5)

    def test_error_claro_si_faltan_columnas(self):
        with tempfile.TemporaryDirectory() as carpeta:
            ruta = escribir_csv_swow(Path(carpeta), ["oso,miel"], cabecera="palabra,respuesta\n")
            with self.assertRaisesRegex(ErrorDeAsociaciones, "faltan las columnas"):
                AsociacionesHumanas.desde_csv(ruta)


class PruebasDeAsociacionesLlm(unittest.TestCase):

    def test_usa_el_cache_sin_clave_de_api_y_pide_clave_si_falta_una_palabra(self):
        with tempfile.TemporaryDirectory() as carpeta:
            cliente = AsociacionesLlm(Path(carpeta), clave_api=None)
            cliente._clave_api = None  # aunque exista la variable de entorno
            cliente._guardar_cache(cliente._nombre_asociaciones("oso"), ["miel", "peluche"])

            self.assertEqual(cliente.asociaciones_de(["oso"]), {"oso": ["miel", "peluche"]})
            with self.assertRaisesRegex(ErrorDeLlm, "Falta la clave"):
                cliente.asociaciones_de(["oso", "luna"])

    def test_los_puentes_comparten_cache_sin_importar_el_orden_de_la_pareja(self):
        with tempfile.TemporaryDirectory() as carpeta:
            cliente = AsociacionesLlm(Path(carpeta), clave_api=None)
            cliente._clave_api = None
            cliente._guardar_cache(cliente._nombre_puentes(("luna", "oso")), ["amor", "miel"])

            self.assertEqual(cliente.puentes_de([("oso", "luna")]), {("oso", "luna"): ["amor", "miel"]})

    def test_interpreta_y_limpia_la_respuesta(self):
        limpias = AsociacionesLlm._interpretar_respuesta(
            json.dumps({"asociaciones": [" Miel ", "miel", "luna de miel", "Peluche", "pardo"]}), "asociaciones")
        self.assertEqual(limpias, ["miel", "peluche", "pardo"])
        puentes = AsociacionesLlm._interpretar_respuesta(
            json.dumps({"evocaciones_primera": ["noche"], "puentes": ["amor"]}), "puentes")
        self.assertEqual(puentes, ["amor"])
        with self.assertRaises(ErrorDeLlm):
            AsociacionesLlm._interpretar_respuesta("no es json", "asociaciones")

    def consultar_puentes(self, *respuestas):
        """Pide los puentes de luna+oso a un cliente falso; devuelve el resultado y las peticiones enviadas."""
        pendientes, peticiones = list(respuestas), []

        def crear(**peticion):
            peticiones.append(peticion)
            motivo, texto = pendientes.pop(0)
            bloques = [SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=texto)]
            return SimpleNamespace(stop_reason=motivo, content=bloques)

        falso = SimpleNamespace(messages=SimpleNamespace(create=crear))
        with tempfile.TemporaryDirectory() as carpeta, mock.patch("llm.anthropic.Anthropic", return_value=falso):
            try:
                return AsociacionesLlm(Path(carpeta), clave_api="x").puentes_de([("luna", "oso")]), peticiones
            except ErrorDeLlm as error:
                return error, peticiones

    def test_pide_json_con_esquema_y_repite_si_la_respuesta_queda_incompleta(self):
        resultado, peticiones = self.consultar_puentes(
            ("schema_enforcement_failed", '{"puentes": ["am'), ("end_turn", '{"puentes": ["miel"]}'))

        self.assertEqual(resultado, {("luna", "oso"): ["miel"]})
        self.assertEqual(len(peticiones), 2)
        self.assertEqual(peticiones[0]["model"], "claude-opus-5-6")
        self.assertEqual(peticiones[0]["output_config"]["format"]["schema"]["required"],
                         ["evocaciones_primera", "evocaciones_segunda", "puentes"])

    def test_un_rechazo_no_se_repite(self):
        resultado, peticiones = self.consultar_puentes(("refusal", ""))
        self.assertIsInstance(resultado, ErrorDeLlm)
        self.assertEqual(len(peticiones), 1)


class AsociacionesFalsas:
    """Sustituye al modelo de lenguaje devolviendo listas fijas."""

    modelo = "falso"

    def asociaciones_de(self, palabras):
        return {"oso": ["peluche", "miel", "abejas"], "luna": ["noche", "miel"], "tren": []}

    def puentes_de(self, parejas):
        return {pareja: ["amor", "noche"] for pareja in parejas}


class PruebasDeBono(unittest.TestCase):

    def setUp(self):
        self.candidatas = IndiceDeCandidatas(["abeja", "miel", "noche", "peluche", "tren", "amor"])
        self.asociaciones = Asociaciones(llm=AsociacionesFalsas(), peso_llm=1.0, peso_puentes=0.0)
        self.asociaciones.preparar(["oso", "luna"], ["oso", "luna"])

    def test_la_fuerza_baja_con_la_posicion_en_la_lista(self):
        bono = self.asociaciones.bono(["oso"], self.candidatas)[:, 0]
        # peluche es la 1.ª (fuerza 1); miel la 2.ª (1 / (1 + 1/5)); abejas -> abeja la 3.ª.
        self.assertAlmostEqual(bono[3], 1.0)
        self.assertAlmostEqual(bono[1], 1 / 1.2, places=5)
        self.assertAlmostEqual(bono[0], 1 / 1.4, places=5)
        self.assertEqual(bono[4], 0.0)

    def test_un_puente_da_bono_a_las_dos_palabras_de_su_pareja_y_a_ninguna_otra(self):
        con_puentes = Asociaciones(llm=AsociacionesFalsas(), peso_llm=0.0, peso_puentes=1.0)
        con_puentes.preparar(["oso", "luna", "tren"], ["oso", "luna"])

        bono = con_puentes.bono(["oso", "luna", "tren"], self.candidatas)
        amor = 5
        self.assertAlmostEqual(bono[amor, 0], 1.0)   # "amor" es el 1.º puente de oso+luna
        self.assertAlmostEqual(bono[amor, 1], 1.0)
        self.assertEqual(bono[amor, 2], 0.0)         # "tren" no está en ninguna pareja

    def test_los_puentes_se_pueden_desactivar(self):
        self.assertFalse(self.asociaciones.usa_puentes)

    def test_el_bono_hace_aparecer_un_puente_que_los_vectores_no_ven(self):
        # Con vectores ortogonales no hay ninguna similitud: solo el bono puede conectar.
        palabras = self.candidatas.palabras
        vectores = np.eye(len(palabras) + 2, dtype=np.float32)
        candidatas = GrupoDePalabras(palabras, vectores[:len(palabras)])
        objetivos = GrupoDePalabras(["oso", "luna"], vectores[len(palabras):])
        sin_evitar = GrupoDePalabras([], np.empty((0, vectores.shape[1]), dtype=np.float32))
        parametros = Parametros(margen_minimo=0.0, suelo_de_ruido=0.1)

        sin_bono = buscar(candidatas, objetivos, sin_evitar, sin_evitar, parametros)
        self.assertEqual(sin_bono, [])

        objetivos.bono = self.asociaciones.bono(objetivos.palabras, self.candidatas)
        resultados = buscar(candidatas, objetivos, sin_evitar, sin_evitar, parametros)
        self.assertEqual(resultados[0].palabra, "miel")  # única candidata asociada a los dos objetivos
        self.assertEqual(resultados[0].cantidad_cubiertos, 2)



if __name__ == "__main__":
    unittest.main()
