"""Ejecuta los ejemplos de la carpeta ejemplos/ y muestra la salida de cada uno."""

import subprocess
import sys
from pathlib import Path

CARPETA_DEL_PROYECTO = Path(__file__).parent

for ruta_ejemplo in sorted((CARPETA_DEL_PROYECTO / "ejemplos").glob("*.json")):
    print(f"\n{'=' * 25} {ruta_ejemplo.name} {'=' * 25}", flush=True)
    subprocess.run(
        [sys.executable, str(CARPETA_DEL_PROYECTO / "puente.py"), "--json", str(ruta_ejemplo)],
        check=True,
    )
