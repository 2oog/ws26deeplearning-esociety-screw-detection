"""Serve ./compressed over HTTP with CORS enabled for Label Studio."""

from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


class CORSHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(Path("images/compressed").resolve()), **kwargs)

    def end_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        super().end_headers()


if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", 8081), CORSHandler)
    print("Serving ./compressed at http://localhost:8081 (Ctrl+C to stop)")
    server.serve_forever()
