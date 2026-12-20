"""Tests de normalización de texto y detección de parentesco léxico."""

import unittest

from texto import FiltroDeParentesco, normalizar


class PruebasDeTexto(unittest.TestCase):

    def test_normalizar_quita_tildes_mayusculas_y_espacios(self):
        self.assertEqual(normalizar("  LÁPIZ "), "lapiz")
        self.assertEqual(normalizar("Canción"), "cancion")

    def test_parentesco_por_igualdad_contencion_raiz_o_prefijo(self):
        filtro = FiltroDeParentesco(["mar", "estrella", "Árbol", "marino"])
        for pariente in ["mar", "marinero", "amarillo", "estrellas", "estrellado", "arbol", "ÁRBOLES", "marinera"]:
            self.assertTrue(filtro.esta_emparentada(pariente), pariente)

    def test_palabras_sin_relacion_no_se_filtran(self):
        filtro = FiltroDeParentesco(["mar", "estrella", "árbol"])
        for ajena in ["nube", "faro", "roca", "viento"]:
            self.assertFalse(filtro.esta_emparentada(ajena), ajena)


if __name__ == "__main__":
    unittest.main()
