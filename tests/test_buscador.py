"""Tests de la puntuación, con vectores sintéticos (no necesitan descargar el modelo)."""

import itertools
import unittest

import numpy as np

from buscador import GrupoDePalabras, Parametros, buscar

DIMENSIONES_DE_PRUEBA = 16


def vectores_unitarios_aleatorios(generador, cantidad):
    vectores = generador.normal(size=(cantidad, DIMENSIONES_DE_PRUEBA)).astype(np.float32)
    return vectores / np.linalg.norm(vectores, axis=1, keepdims=True)


def grupo_vacio(dimensiones=DIMENSIONES_DE_PRUEBA):
    return GrupoDePalabras([], np.empty((0, dimensiones), dtype=np.float32))


def puntuacion_por_fuerza_bruta(vector, objetivos, evitar, criticas, parametros):
    """Calcula la mejor puntuación de una candidata probando TODOS los subconjuntos."""
    similitudes_objetivos = objetivos.vectores @ vector
    riesgo_evitar = max(0.0, *(evitar.vectores @ vector)) if evitar.palabras else 0.0
    riesgo_critico = (parametros.factor_critico * max(0.0, *(criticas.vectores @ vector))
                      if criticas.palabras else 0.0)
    riesgo = max(riesgo_evitar, riesgo_critico)

    mejor = None
    tamano_maximo = min(parametros.tamano_maximo_subconjunto, len(objetivos.palabras))
    for tamano in range(1, tamano_maximo + 1):
        for subconjunto in itertools.combinations(range(len(objetivos.palabras)), tamano):
            similitudes_del_subconjunto = [similitudes_objetivos[i] for i in subconjunto]
            similitud_minima = min(similitudes_del_subconjunto)
            similitud_media = sum(similitudes_del_subconjunto) / len(similitudes_del_subconjunto)
            cercania = (1 - parametros.peso_media) * similitud_minima + parametros.peso_media * similitud_media
            margen = cercania - riesgo
            if similitud_minima - riesgo >= parametros.margen_minimo and similitud_minima >= parametros.suelo_de_ruido:
                puntuacion = (tamano ** parametros.peso_cobertura) * margen
                if mejor is None or puntuacion > mejor:
                    mejor = puntuacion
    return mejor


class PruebasDeBusqueda(unittest.TestCase):

    def test_coincide_con_probar_todos_los_subconjuntos(self):
        generador = np.random.default_rng(0)
        candidatas = GrupoDePalabras([f"cand{i:04d}" for i in range(300)],
                                     vectores_unitarios_aleatorios(generador, 300))
        objetivos = GrupoDePalabras([f"obj{i}" for i in range(6)], vectores_unitarios_aleatorios(generador, 6))
        evitar = GrupoDePalabras([f"evi{i}" for i in range(3)], vectores_unitarios_aleatorios(generador, 3))
        criticas = GrupoDePalabras(["cri0"], vectores_unitarios_aleatorios(generador, 1))
        # Umbrales bajos para que muchas candidatas aleatorias sean válidas.
        parametros = Parametros(margen_minimo=-1.0, suelo_de_ruido=-1.0, cantidad_resultados=300)

        resultados = buscar(candidatas, objetivos, evitar, criticas, parametros)

        indice_por_palabra = {palabra: i for i, palabra in enumerate(candidatas.palabras)}
        self.assertGreater(len(resultados), 0)
        for resultado in resultados:
            esperada = puntuacion_por_fuerza_bruta(
                candidatas.vectores[indice_por_palabra[resultado.palabra]], objetivos, evitar, criticas, parametros)
            self.assertAlmostEqual(resultado.puntuacion, esperada, places=5)

    def test_una_palabra_critica_pesa_mas_que_una_a_evitar(self):
        # Mundo de 2 dimensiones. La candidata tiene cercanía 0,90 con el objetivo y
        # similitud 0,785 con la palabra peligrosa: como "evitar" el margen es 0,115
        # (válida); como "crítica" el riesgo sería 3 x 0,785 y quedaría descartada.
        candidata = np.array([[0.9, 0.436]], dtype=np.float32)
        candidata /= np.linalg.norm(candidata)
        peligrosa = np.array([[0.436, 0.9]], dtype=np.float32)
        peligrosa /= np.linalg.norm(peligrosa)
        objetivos = GrupoDePalabras(["objetivo"], np.array([[1.0, 0.0]], dtype=np.float32))
        candidatas = GrupoDePalabras(["candidata"], candidata)
        parametros = Parametros(margen_minimo=0.05, suelo_de_ruido=0.0, factor_critico=3.0)

        como_evitar = buscar(candidatas, objetivos, GrupoDePalabras(["peligro"], peligrosa),
                             grupo_vacio(dimensiones=2), parametros)
        como_critica = buscar(candidatas, objetivos, grupo_vacio(dimensiones=2),
                              GrupoDePalabras(["peligro"], peligrosa), parametros)

        self.assertEqual(len(como_evitar), 1)
        self.assertFalse(como_evitar[0].peligrosa_es_critica)
        self.assertEqual(como_critica, [])  # el factor 3 empuja el riesgo por encima de la cercanía

    def test_descarta_candidatas_emparentadas_con_la_entrada(self):
        vectores = np.array([[1, 0], [1, 0], [1, 0], [1, 0]], dtype=np.float32)
        candidatas = GrupoDePalabras(["marinero", "estrellado", "arbol", "nube"], vectores)
        objetivos = GrupoDePalabras(["mar", "estrella", "Árbol"], np.tile([[1, 0]], (3, 1)).astype(np.float32))
        parametros = Parametros(margen_minimo=0.0, suelo_de_ruido=0.0)

        resultados = buscar(candidatas, objetivos, grupo_vacio(dimensiones=2),
                            grupo_vacio(dimensiones=2), parametros)

        self.assertEqual([r.palabra for r in resultados], ["nube"])


if __name__ == "__main__":
    unittest.main()
