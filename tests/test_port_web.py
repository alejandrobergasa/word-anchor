"""Ejecuta el test del port a JavaScript (tests/test_port_web.mjs) desde pytest.

Necesita Node.js y el archivo web/datos/vectores.bin (lo genera exportar_web.py); si falta
alguno, el test se salta.

  * Estricto: Python y JavaScript con los MISMOS vectores cuantizados deben coincidir exactamente.
  * Frente a la referencia sin cuantizar (tests/referencia_planes.json, si existe): las pistas
    deben coincidir o la diferencia debe explicarse por la cuantización.
"""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

CARPETA = Path(__file__).resolve().parent.parent
VECTORES = CARPETA / "web" / "datos" / "vectores.bin"
REFERENCIA = CARPETA / "tests" / "referencia_planes.json"

necesita_node_y_vectores = pytest.mark.skipif(
    shutil.which("node") is None or not VECTORES.exists(),
    reason="Hace falta Node.js y web/datos/vectores.bin (python exportar_web.py --referencia).")


def _ejecutar_node(*argumentos: str) -> None:
    proceso = subprocess.run(["node", str(CARPETA / "tests" / "test_port_web.mjs"), *argumentos],
                             capture_output=True, text=True, encoding="utf-8")
    print(proceso.stdout)
    assert proceso.returncode == 0, proceso.stdout + proceso.stderr


@necesita_node_y_vectores
def test_port_exacto_con_los_mismos_vectores(tmp_path):
    referencia = tmp_path / "referencia_cuantizada.json"
    subprocess.run([sys.executable, str(CARPETA / "tests" / "generar_referencia_web.py"),
                    str(VECTORES), str(referencia)], check=True)
    _ejecutar_node("--vectores", str(VECTORES), "--referencia", str(referencia), "--estricto")


@necesita_node_y_vectores
@pytest.mark.skipif(not REFERENCIA.exists(), reason="Falta tests/referencia_planes.json")
def test_port_frente_a_python_sin_cuantizar():
    _ejecutar_node("--vectores", str(VECTORES), "--referencia", str(REFERENCIA))
