"""Tests del reparto de objetivos en pistas (no necesitan descargar el modelo)."""

import unittest

from buscador import Resultado
from planificador import elegir_pistas


def pista(palabra, objetivos, margen=0.1):
    """Una pista de ejemplo con el margen indicado (cercanía - riesgo)."""
    return Resultado(palabra=palabra, objetivos_cubiertos=list(objetivos), cercania=margen, riesgo=0.0,
                     puntuacion=margen, palabra_peligrosa=None, similitud_peligrosa=0.0,
                     peligrosa_es_critica=False)


def grupo(*objetivos):
    return frozenset(objetivos)


class PruebasDelPlan(unittest.TestCase):

    def test_prefiere_grupos_del_tamano_ideal_con_el_mismo_numero_de_pistas(self):
        objetivos = ["a", "b", "c", "d", "e", "f"]
        opciones = {
            grupo("a", "b", "c"): [pista("uno", "abc")],
            grupo("d", "e", "f"): [pista("dos", "def")],
            grupo("a", "b", "c", "d"): [pista("tres", "abcd", margen=0.5)],
            grupo("e", "f"): [pista("cuatro", "ef", margen=0.5)],
        }

        pistas, sin_cubrir = elegir_pistas(opciones, objetivos, tamano_ideal=3)

        self.assertEqual(sorted(p.palabra for p in pistas), ["dos", "uno"])
        self.assertEqual(sin_cubrir, [])

    def test_prefiere_menos_pistas_aunque_el_margen_sea_menor(self):
        objetivos = ["a", "b", "c"]
        opciones = {
            grupo("a", "b", "c"): [pista("junta", "abc", margen=0.05)],
            grupo("a"): [pista("sola_a", "a", margen=0.9)],
            grupo("b"): [pista("sola_b", "b", margen=0.9)],
            grupo("c"): [pista("sola_c", "c", margen=0.9)],
        }

        pistas, _ = elegir_pistas(opciones, objetivos, tamano_ideal=3)

        self.assertEqual([p.palabra for p in pistas], ["junta"])

    def test_una_palabra_no_se_usa_como_pista_de_dos_grupos(self):
        objetivos = ["a", "b", "c", "d"]
        opciones = {
            grupo("a", "b"): [pista("repetida", "ab", margen=0.5), pista("otra_ab", "ab", margen=0.1)],
            grupo("c", "d"): [pista("repetida", "cd", margen=0.5), pista("otra_cd", "cd", margen=0.1)],
        }

        pistas, sin_cubrir = elegir_pistas(opciones, objetivos, tamano_ideal=2)

        palabras = [p.palabra for p in pistas]
        self.assertEqual(len(palabras), 2)
        self.assertEqual(len(set(palabras)), 2)
        self.assertEqual(sin_cubrir, [])

    def test_informa_de_los_objetivos_sin_ninguna_pista(self):
        objetivos = ["a", "b", "c"]
        opciones = {grupo("a", "b"): [pista("ab", "ab")]}

        pistas, sin_cubrir = elegir_pistas(opciones, objetivos, tamano_ideal=3)

        self.assertEqual([p.palabra for p in pistas], ["ab"])
        self.assertEqual(sin_cubrir, ["c"])


if __name__ == "__main__":
    unittest.main()
