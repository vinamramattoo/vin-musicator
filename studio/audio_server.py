"""Lightweight local HTTP server with Range support for persistent audio playback."""
from __future__ import annotations

import mimetypes
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

from .library import get_song


class _AudioHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return

    def do_GET(self) -> None:  # noqa: N802
        match = re.match(r"^/audio/([a-zA-Z0-9_-]+)", self.path.split("?")[0])
        if not match:
            self.send_error(404)
            return
        song_id = unquote(match.group(1))
        song = get_song(song_id)
        if not song:
            self.send_error(404)
            return
        file_path = Path(song["audio_path"])
        if not file_path.is_file():
            self.send_error(404)
            return

        size = file_path.stat().st_size
        mime = mimetypes.guess_type(str(file_path))[0] or "audio/flac"
        range_hdr = self.headers.get("Range")

        start, end = 0, size - 1
        status = 200
        if range_hdr:
            m = re.match(r"bytes=(\d*)-(\d*)", range_hdr)
            if m:
                if m.group(1):
                    start = int(m.group(1))
                if m.group(2):
                    end = min(int(m.group(2)), size - 1)
                if start <= end < size:
                    status = 206

        length = end - start + 1
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        self.send_header("Access-Control-Allow-Origin", "*")
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()

        with file_path.open("rb") as f:
            f.seek(start)
            remaining = length
            while remaining > 0:
                chunk = f.read(min(65536, remaining))
                if not chunk:
                    break
                try:
                    self.wfile.write(chunk)
                except BrokenPipeError:
                    break
                remaining -= len(chunk)


def start_audio_server() -> int:
    """Start the background audio HTTP server and return its bound port."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), _AudioHandler)
    server.daemon_threads = True
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return port
