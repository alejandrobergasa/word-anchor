"""Ejecuta el test del port a JavaScript (tests/test_port_web.mjs).

Necesita Node.js y el archivo web/datos/vectores.bin (lo genera exportar_web.py); si falta
alguno, el test se salta.

  * Estricto: Python y JavaScript con los MISMOS vectores cuantizados deben coincidir exactamente.
  * Frente a la referencia sin cuantizar (tests/referencia_planes.json): las pistas deben
    coincidir o la diferencia debe explicarse por la cuantización (el test la describe).
"""

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

CARPETA = Path(__file__).resolve().parent.parent
VECTORES = CARPETA / "web" / "datos" / "vectores.bin"
REFERENCIA = CARPETA / "tests" / "referencia_planes.json"


def _ejecutar_node(caso: unittest.TestCase, *argumentos: str) -> None:
    proceso = subprocess.run(["node", str(CARPETA / "tests" / "test_port_web.mjs"), *argumentos],
                             capture_output=True, text=True, encoding="utf-8")
    print(proceso.stdout)
    caso.assertEqual(proceso.returncode, 0, proceso.stdout + proceso.stderr)


@unittest.skipIf(shutil.which("node") is None or not VECTORES.exists(),
                 "Hace falta Node.js y web/datos/vectores.bin (python exportar_web.py --referencia).")
class TestPortWeb(unittest.TestCase):
    def test_port_exacto_con_los_mismos_vectores(self):
        with tempfile.TemporaryDirectory() as carpeta:
            referencia = Path(carpeta) / "referencia_cuantizada.json"
            subprocess.run([sys.executable, str(CARPETA / "tests" / "generar_referencia_web.py"),
                            str(VECTORES), str(referencia)], check=True)
            _ejecutar_node(self, "--vectores", str(VECTORES), "--referencia", str(referencia), "--estricto")

    @unittest.skipIf(not REFERENCIA.exists(), "Falta tests/referencia_planes.json")
    def test_port_frente_a_python_sin_cuantizar(self):
        _ejecutar_node(self, "--vectores", str(VECTORES), "--referencia", str(REFERENCIA))


if __name__ == "__main__":
    unittest.main()
