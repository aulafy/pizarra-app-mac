"""Descarga de los modelos desde las Releases de GitHub con un clic: sin Hugging Face ni pasos manuales.

Cada modelo es un .zip (o un .tar partido en trozos de < 2 GB, el límite de GitHub) con su suma SHA-256. Se descarga
a una carpeta temporal, se comprueba la suma y se descomprime en models/. Los trozos de un .tar se leen en orden y
cada uno se borra en cuanto se ha usado (no hace falta el doble de espacio).
La lista de archivos y sumas está en models_manifest.json (junto a este archivo).
"""
from __future__ import annotations

import hashlib
import json
import shutil
import tarfile
import threading
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
MANIFEST = Path(__file__).with_name("models_manifest.json")
JOB: dict = {"running": False, "group": None, "file": None, "done": 0, "total": 0, "error": None}


def manifest() -> dict:
    return json.loads(MANIFEST.read_text())


def installed(group: str) -> bool:
    return all((MODELS / item["installs"]).exists() for item in manifest()["groups"][group]["items"])


def _download(url: str, dest: Path, sha: str, size: int) -> None:
    h = hashlib.sha256()
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "Pizarra"})
    with urllib.request.urlopen(req, timeout=60) as r, tmp.open("wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk); h.update(chunk)
            JOB["done"] += len(chunk)
    if h.hexdigest() != sha:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"La descarga de {dest.name} está incompleta o dañada; vuelve a intentarlo")
    tmp.replace(dest)


class _Parts:
    """Lee varios trozos seguidos como un solo archivo y borra cada trozo al terminar de leerlo."""

    def __init__(self, paths: list[Path]):
        self.paths, self.f = list(paths), None

    def read(self, n: int = -1) -> bytes:
        out = b""
        while self.paths or self.f:
            if self.f is None:
                self.f = self.paths[0].open("rb")
            chunk = self.f.read(n if n > 0 else 1 << 20)
            if chunk:
                out += chunk
                if n > 0 and len(out) >= n:
                    return out
                if n <= 0:
                    continue
            else:
                self.f.close(); self.paths[0].unlink(missing_ok=True); self.paths.pop(0); self.f = None
                if n > 0 and out:
                    return out
        return out


def install(group: str, base_url: str | None = None) -> None:
    m = manifest()
    base = (base_url or m["base_url"]).rstrip("/") + "/"
    items = m["groups"][group]["items"]
    tmpdir = MODELS / ".descargas"
    tmpdir.mkdir(parents=True, exist_ok=True)
    JOB.update(running=True, group=group, done=0, error=None,
               total=sum(p["size"] for it in items if not (MODELS / it["installs"]).exists() for p in it["files"]))
    try:
        for it in items:
            if (MODELS / it["installs"]).exists():
                continue
            local = []
            for p in it["files"]:
                JOB["file"] = p["name"]
                dest = tmpdir / p["name"]
                if not (dest.exists() and dest.stat().st_size == p["size"]):
                    _download(base + p["name"], dest, p["sha256"], p["size"])
                else:
                    JOB["done"] += p["size"]
                local.append(dest)
            JOB["file"] = f"descomprimiendo {it['installs']}"
            if it["format"] == "zip":
                with zipfile.ZipFile(local[0]) as z:
                    z.extractall(MODELS)
                local[0].unlink()
            else:                                            # tar partido en trozos
                with tarfile.open(fileobj=_Parts(local), mode="r|") as t:
                    t.extractall(MODELS, filter="data")
        shutil.rmtree(tmpdir, ignore_errors=True)
    except Exception as e:  # noqa: BLE001
        JOB["error"] = friendly_error(e)
    finally:
        JOB.update(running=False, file=None)


def start(group: str, base_url: str | None = None) -> bool:
    if JOB["running"]:
        return False
    threading.Thread(target=install, args=(group, base_url), daemon=True).start()
    return True


def friendly_error(e: Exception) -> str:
    """Mensaje para el entrenador, sin jerga: qué pasa y qué hacer."""
    import urllib.error
    t = str(e)
    if isinstance(e, urllib.error.HTTPError) and e.code in (403, 404):
        return ("Los modelos no están disponibles ahora mismo en la página de descarga. Vuelve a intentarlo más tarde; "
                "si sigue igual, mira «MODELOS.md» en la página de Pizarra.")
    if isinstance(e, (urllib.error.URLError, TimeoutError, ConnectionError)) or "timed out" in t:
        return "No hay conexión a internet (o se ha cortado). Comprueba el wifi y vuelve a pulsar «Descargar modelos»."
    if "No space" in t or "Errno 28" in t:
        return "No queda espacio en el disco del Mac. Libera espacio (hacen falta unos 3 GB) y vuelve a pulsar."
    if "dañada" in t:
        return "Un archivo llegó dañado. Vuelve a pulsar «Descargar modelos» para bajarlo otra vez."
    return "No se pudo descargar: " + t[:200]

