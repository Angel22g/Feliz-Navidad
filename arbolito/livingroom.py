"""livingroom.py — Escena navideña animada en alta definición para Yessenia.

Ejecuta este archivo en Visual Studio Code (F5 o `python livingroom.py`):
  1. Sintetiza la cajita musical estéreo y la chimenea (`christmas.wav`).
  2. Abre la escena navideña fluida en alta definición (sin código en pantalla).
  3. Muestra la dedicatoria pintada en la pared junto a las medias:
     YESSENIA · FELIZ NAVIDAD · TKM.
"""

from __future__ import annotations

import functools
import http.server
import json
import mimetypes
import os
import threading
import webbrowser
from typing import Any

import music

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WEB_DIR = os.path.join(BASE_DIR, "web")
WAV_PATH = os.path.join(BASE_DIR, "christmas.wav")

HOST = "127.0.0.1"
PORT = 8765
FPS = 60

DEDICATION = {
    "name": "YESSENIA",
    "greeting": "FELIZ NAVIDAD",
    "closing": "TKM",
}


class CozyHandler(http.server.SimpleHTTPRequestHandler):
    """Sirve la escena navideña en HD, datos de sincronización y audio WAV."""

    def log_message(self, format: str, *args: Any) -> None:
        pass

    def do_GET(self) -> None:
        route = self.path.split("?", 1)[0]

        if route == "/api/data":
            payload = {
                "fps": FPS,
                "dedication": DEDICATION,
                "timeline": music.timeline_payload(),
            }
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
            return

        if route == "/christmas.wav":
            self._serve_wav()
            return

        super().do_GET()

    def _serve_wav(self) -> None:
        if not os.path.exists(WAV_PATH):
            music.render_wav(WAV_PATH)
        size = os.path.getsize(WAV_PATH)
        range_header = self.headers.get("Range")
        start, end = 0, size - 1
        status = 200
        if range_header and range_header.startswith("bytes="):
            spec = range_header[6:].split("-", 1)
            if spec[0].strip():
                start = int(spec[0].strip())
            if len(spec) > 1 and spec[1].strip():
                end = min(int(spec[1].strip()), size - 1)
            status = 206

        length = end - start + 1
        self.send_response(status)
        self.send_header("Content-Type", "audio/wav")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()

        try:
            with open(WAV_PATH, "rb") as f:
                f.seek(start)
                remaining = length
                while remaining > 0:
                    chunk = f.read(min(65536, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
        except (BrokenPipeError, ConnectionResetError):
            pass


class ReusableHTTPServer(http.server.ThreadingHTTPServer):
    allow_reuse_address = os.name != "nt"
    daemon_threads = True


def _bind_server(handler: Any) -> tuple[ReusableHTTPServer, int]:
    """Abre el servidor en PORT; si está ocupado, prueba puertos libres siguientes."""
    for candidate in list(range(PORT, PORT + 20)) + [0]:
        try:
            srv = ReusableHTTPServer((HOST, candidate), handler)
            return srv, srv.server_address[1]
        except OSError:
            continue
    raise RuntimeError("No se encontró un puerto local disponible.")


def main() -> None:
    mimetypes.add_type("text/html; charset=utf-8", ".html")
    mimetypes.add_type("image/jpeg", ".jpg")
    if not os.path.exists(WAV_PATH):
        print("Sintetizando cajita musical y chimenea (christmas.wav)...")
        music.render_wav(WAV_PATH)
    print(f"Audio listo: {WAV_PATH}", flush=True)

    handler = functools.partial(CozyHandler, directory=WEB_DIR)
    server, actual_port = _bind_server(handler)
    url = f"http://{HOST}:{actual_port}"
    print(f"Abriendo escena navideña para {DEDICATION['name']} en {url}", flush=True)
    print("Presiona Ctrl+C para detener.", flush=True)

    def _open_browser() -> None:
        try:
            opened = webbrowser.open(url, new=2)
            if not opened and os.name == "nt":
                os.startfile(url)  # type: ignore[attr-defined]
        except Exception:
            if os.name == "nt":
                os.startfile(url)  # type: ignore[attr-defined]

    threading.Timer(0.5, _open_browser).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nFeliz Navidad! Cerrando servidor...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
