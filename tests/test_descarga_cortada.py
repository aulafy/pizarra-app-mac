"""A model download continues where it stopped when the connection drops, and does not insist when the file is missing."""
import hashlib
import sys
import tempfile
import threading
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analytics import models_dl as m  # noqa: E402

DATA = bytes(range(256)) * 12000
SEEN = []


class Server(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        rng = self.headers.get("Range"); SEEN.append((self.path, rng))
        if self.path == "/missing":
            return self.send_error(404)
        start = int(rng[6:-1]) if rng and self.path != "/norange" else 0
        rest = DATA[start:]
        self.send_response(206 if start else 200); self.send_header("Content-Length", str(len(rest))); self.end_headers()
        cut = self.path == "/cuts" or len([1 for p, _ in SEEN if p == self.path]) == 1
        self.wfile.write(rest[:1_000_000] if cut else rest)      # drops the connection after 1 MB
        self.close_connection = True


def main():
    m.WAITS = (0, 0, 0)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Server); threading.Thread(target=srv.serve_forever, daemon=True).start()
    url, sha = f"http://127.0.0.1:{srv.server_port}", hashlib.sha256(DATA).hexdigest()
    with tempfile.TemporaryDirectory() as t:
        for name in ("cuts", "norange"):
            m.JOB["done"] = 7
            m._download(f"{url}/{name}", Path(t) / name, sha, len(DATA))
            assert (Path(t) / name).read_bytes() == DATA and m.JOB["done"] == 7 + len(DATA), name
        starts = [r for p, r in SEEN if p == "/cuts"]
        assert starts[0] is None and len(starts) == 4 and starts[-1] == "bytes=3000000-", starts

        (Path(t) / "later.part").write_bytes(DATA[:500_000])      # the app was closed half way
        SEEN.clear(); m._download(f"{url}/later", Path(t) / "later", sha, len(DATA))
        assert SEEN[0][1] == "bytes=500000-"

        SEEN.clear()
        try:
            m._download(f"{url}/missing", Path(t) / "missing", sha, len(DATA)); raise AssertionError("no error")
        except urllib.error.HTTPError as e:
            assert e.code == 404 and len(SEEN) == 1
        (Path(t) / "bad.part").write_bytes(b"x" * len(DATA))
        try:
            m._download(f"{url}/bad", Path(t) / "bad", sha, len(DATA)); raise AssertionError("no error")
        except RuntimeError:
            assert not (Path(t) / "bad.part").exists()
    srv.shutdown()


if __name__ == "__main__":
    main()
    print("descarga cortada: OK")
