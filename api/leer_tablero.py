"""Función de Vercel: POST /api/leer_tablero con la foto del tablero (JPEG o PNG) en el cuerpo.

Devuelve {"palabras": [25 palabras fila a fila], "detecciones": [...]}. La página reduce la
foto antes de enviarla para no pasar el límite de 4,5 MB por petición de Vercel.
"""

import json
import sys
from http.server import BaseHTTPRequestHandler
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _ocr import leer_tablero  # noqa: E402

TAMANO_MAXIMO = 4_400_000


class handler(BaseHTTPRequestHandler):
    def _responder(self, estado: int, datos: dict) -> None:
        cuerpo = json.dumps(datos, ensure_ascii=False).encode("utf-8")
        self.send_response(estado)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(cuerpo)))
        self.end_headers()
        self.wfile.write(cuerpo)

    def do_GET(self):
        self._responder(200, {"ok": True, "uso": "POST con la imagen en el cuerpo"})

    def do_POST(self):
        longitud = int(self.headers.get("Content-Length") or 0)
        if longitud <= 0:
            return self._responder(400, {"error": "Falta la imagen."})
        if longitud > TAMANO_MAXIMO:
            return self._responder(413, {"error": "La imagen es demasiado grande."})
        try:
            self._responder(200, leer_tablero(self.rfile.read(longitud)))
        except Exception as error:  # la página muestra el mensaje
            self._responder(500, {"error": f"No se pudo leer la foto: {error}"})
