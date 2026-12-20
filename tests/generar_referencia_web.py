"""Genera la referencia de los ejemplos en Python a partir del archivo de vectores de la web.

    python tests/generar_referencia_web.py [vectores.bin] [salida.json]

Con los mismos vectores cuantizados que usa el navegador, el port a JavaScript debe dar
exactamente los mismos planes (lo comprueba `tests/test_port_web.mjs --estricto`).
"""

import sys
from pathlib import Path

CARPETA = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CARPETA))

from espacio_web import EspacioWeb  # noqa: E402
from exportar_web import RUTA_SALIDA_POR_DEFECTO, generar_referencia  # noqa: E402

if __name__ == "__main__":
    ruta_bin = Path(sys.argv[1]) if len(sys.argv) > 1 else RUTA_SALIDA_POR_DEFECTO
    salida = Path(sys.argv[2]) if len(sys.argv) > 2 else CARPETA / "tests" / "referencia_planes_cuantizada.json"
    generar_referencia(EspacioWeb(ruta_bin), salida)
