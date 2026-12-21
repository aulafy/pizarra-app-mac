"""Un partido entero en un archivo .pizarra: para pasarlo a otro Mac, dárselo a otro entrenador o guardarlo fuera.

Es un ZIP con pizarra.json (qué es), datos.zip (ficha, cuaderno y análisis) y el vídeo sin volver a comprimir.
Al importar, el archivo se trata como de un desconocido: solo entran los nombres previstos, nunca fuera de la carpeta del
partido, con tope de tamaño y sin caracteres que la web pudiera tomar por código.
"""
from __future__ import annotations

import io
import json
import re
import shutil
import subprocess
import tempfile
import threading
import zipfile
import zlib
from pathlib import Path

from . import biblioteca

ROOT = biblioteca.DATA.parents[1]
FORMATO = 1
ID = re.compile(r"^p\d{8}_\d{6}_[0-9a-f]{4}(_[\w-]{1,40})?$")
SALIDA = re.compile(r"^[\w][\w.-]{0,80}\.(csv|json|npz)$")    # lo que hay en output/<id>/: datos, nunca programas
WEB = re.compile(r"^(_guia|_guia_mejores|_pista_equipos)?\.json$|^\.jpg$")
MAX_DATOS = 6_000_000_000                                  # datos descomprimidos (un partido entero ocupa unos 500 MB)
# ficha: lo que describe el partido. El estado, las rutas y los avisos los pone este Mac
FICHA = {"title", "competition", "matchday", "date", "venue", "teams", "our", "players", "players_ref", "roster", "context", "profile",
         "credit", "feedback", "fix_no", "fix_no_ref", "calibration", "role_names", "result", "track_roles", "track_roles_ref",
         "teams_checked", "players_lost", "created", "filename", "seconds", "possession", "possession_share", "teams_doubtful",
         "calib_quality", "processed", "recalibrated", "numbers_read", "numbers_at", "official", "parts", "permission"}
_uno = threading.Lock()                                    # una importación cada vez
PELIGRO = str.maketrans({"<": "‹", ">": "›", '"': "”", "`": "’"})


class NoValido(ValueError):
    """El archivo no es un partido de Pizarra, está dañado o es de una versión más nueva."""


def _rutas(mid: str) -> dict:
    return dict(web=biblioteca.DATA, out=ROOT / "output" / mid, video=ROOT / "uploads" / f"{mid}.mp4")


# ---------------- exportar ----------------
def _datos(mid: str, m: dict, dst: Path) -> None:
    r, c = _rutas(mid), biblioteca.leer(biblioteca.CUADERNO)
    cuaderno = dict(books={k: v for k, v in c["books"].items() if k.split("|")[0] == mid},
                    reviews={k: v for k, v in c.get("reviews", {}).items() if k == mid},
                    players=[p for p in c.get("players", []) if str(p.get("scope", "")).startswith(f"match:{mid}:")])
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED, compresslevel=4) as z:
        z.writestr("ficha.json", json.dumps({k: v for k, v in m.items() if k in FICHA}, ensure_ascii=False))
        z.writestr("cuaderno.json", json.dumps(cuaderno, ensure_ascii=False))
        for p in sorted(r["web"].glob(f"{mid}*")):
            if p.is_file() and WEB.match(p.name[len(mid):]):
                z.write(p, f"web/{p.name[len(mid):].lstrip('_.')}")
        for p in sorted(r["out"].iterdir()) if r["out"].exists() else []:
            if p.is_file() and SALIDA.match(p.name):
                z.write(p, f"output/{p.name}")


class _Cuenta(io.RawIOBase):
    """Destino que solo cuenta bytes: así el navegador sabe el tamaño y una descarga cortada se nota."""
    n = 0

    def writable(self):
        return True

    def write(self, b):
        self.n += len(b)
        return len(b)


def _escribir(dst, info: bytes, partes: list[tuple[str, Path]], ceros: bool) -> None:
    nada = bytes(1 << 20)
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_STORED) as z:
        z.writestr("pizarra.json", info)
        for nombre, p in partes:
            falta = p.stat().st_size
            with p.open("rb") as f, z.open(zipfile.ZipInfo(nombre), "w", force_zip64=True) as w:
                while falta:
                    b = nada[:min(len(nada), falta)] if ceros else f.read(min(1 << 20, falta))
                    if not b:
                        raise OSError(f"{p.name} ha cambiado durante la copia")
                    w.write(b); falta -= len(b)


class Paquete:
    """with Paquete(partido) as p: p.tamano; p.enviar(destino)"""

    def __init__(self, m: dict, version: str, con_video: bool = True):
        self.mid, self.m, self.version, self.con_video = m["id"], m, version, con_video

    def __enter__(self):
        fd = tempfile.NamedTemporaryFile(dir=ROOT / "output", prefix=".paquete-", suffix=".zip", delete=False)
        fd.close()
        self.tmp = Path(fd.name)
        try:
            _datos(self.mid, self.m, self.tmp)
            v = _rutas(self.mid)["video"]
            self.partes = [("datos.zip", self.tmp), *([("video.mp4", v.resolve())] if self.con_video and v.exists() else [])]
            self.info = json.dumps(dict(pizarra=FORMATO, version=self.version, id=self.mid, title=self.m.get("title"), video=len(self.partes) > 1), ensure_ascii=False).encode()
            c = _Cuenta()
            _escribir(c, self.info, self.partes, ceros=True)
            self.tamano = c.n
        except BaseException:
            self.tmp.unlink(missing_ok=True)
            raise
        return self

    def enviar(self, dst) -> None:
        _escribir(_SinVuelta(dst), self.info, self.partes, ceros=False)

    def __exit__(self, *a):
        self.tmp.unlink(missing_ok=True)


class _SinVuelta(io.RawIOBase):
    """El destino es una conexión: no se puede volver atrás (zipfile lo respeta si tell() no existe)."""

    def __init__(self, dst):
        self.dst = dst

    def writable(self):
        return True

    def write(self, b):
        self.dst.write(b)
        return len(b)


# ---------------- importar ----------------
def _limpio(x):
    """Sin comillas dobles ni < >: la web escribe estos textos en la página."""
    if isinstance(x, str):
        return x.translate(PELIGRO)
    if isinstance(x, list):
        return [_limpio(v) for v in x]
    if isinstance(x, dict):
        return {_limpio(k): _limpio(v) for k, v in x.items()}
    return x


def _json(z: zipfile.ZipFile, nombre: str, tipo):
    try:
        d = json.loads(z.read(nombre))
    except KeyError:
        raise NoValido("Al archivo le faltan partes: pide que te lo manden otra vez") from None
    except ValueError:
        raise NoValido("El archivo está dañado: pide que te lo manden otra vez") from None
    if not isinstance(d, tipo):
        raise NoValido("El archivo no es un partido de Pizarra")
    return _limpio(d)


def importar(archivo: Path) -> dict:
    """Mete el partido en la biblioteca y devuelve su ficha. Si algo falla no deja nada a medias."""
    try:
        with _uno, zipfile.ZipFile(archivo) as z:
            return _importar(z)
    except NoValido:
        raise
    except (zipfile.BadZipFile, zipfile.LargeZipFile, zlib.error, EOFError, NotImplementedError, RuntimeError, KeyError, ValueError):
        raise NoValido("El archivo está dañado o no es un partido de Pizarra") from None


def _importar(z: zipfile.ZipFile) -> dict:
    info = _json(z, "pizarra.json", dict)
    if not isinstance(info.get("pizarra"), int) or info["pizarra"] < 1:
        raise NoValido("El archivo no es un partido de Pizarra")
    if info["pizarra"] > FORMATO:
        raise NoValido("Este partido es de una versión más nueva de Pizarra: actualiza la aplicación y vuelve a intentarlo")
    mid = info.get("id")
    if not isinstance(mid, str) or not ID.match(mid):
        raise NoValido("El archivo no es un partido de Pizarra")
    if any(m["id"] == mid for m in biblioteca.leer()):
        raise FileExistsError("Este partido ya está en la biblioteca. Si quieres sustituirlo, borra antes el que tienes")
    if any(i.compress_type != zipfile.ZIP_STORED for i in z.infolist() if i.filename in ("datos.zip", "video.mp4")):
        raise NoValido("El archivo no es un partido de Pizarra")
    video = next((i for i in z.infolist() if i.filename == "video.mp4"), None)
    if video is None:
        raise NoValido("Este archivo no lleva el vídeo del partido")
    r = _rutas(mid)
    obra = Path(tempfile.mkdtemp(dir=ROOT / "output", prefix=".importar-"))
    try:
        (obra / "out").mkdir(); (obra / "web").mkdir()
        with z.open("datos.zip") as f, (obra / "datos.zip").open("wb") as g:
            shutil.copyfileobj(f, g, 1 << 20)
        with zipfile.ZipFile(obra / "datos.zip") as d:
            total = sum(i.file_size for i in d.infolist())
            if total > MAX_DATOS or total + video.file_size * 2 + 1_000_000_000 > shutil.disk_usage(ROOT).free:
                raise NoValido("No hay espacio en el disco para este partido")
            ficha, cuaderno = _json(d, "ficha.json", dict), _json(d, "cuaderno.json", dict)
            hay = set()
            for i in d.infolist():
                carpeta, _, nombre = i.filename.partition("/")
                if carpeta == "output" and SALIDA.match(nombre):
                    destino = obra / "out" / nombre
                elif carpeta == "web" and nombre in ("json", "jpg", "guia.json", "guia_mejores.json", "pista_equipos.json"):
                    destino = obra / "web" / (f"{mid}.{nombre}" if nombre in ("json", "jpg") else f"{mid}_{nombre}")
                else:
                    continue                               # nada más entra: ni rutas con .., ni programas, ni páginas
                hay.add(i.filename)
                if nombre.endswith("json"):
                    destino.write_text(json.dumps(_json(d, i.filename, (dict, list)), ensure_ascii=False))
                else:
                    with d.open(i) as f, destino.open("wb") as g:
                        if nombre.endswith(".csv"):
                            while b := f.read(1 << 20):
                                g.write(b.replace(b"<", b" ").replace(b">", b" "))
                        else:
                            shutil.copyfileobj(f, g, 1 << 20)
            if "web/json" not in hay or "output/meta.json" not in hay:
                raise NoValido("Al archivo le falta el análisis del partido")
        if not (obra / "web" / f"{mid}.jpg").exists() or (obra / "web" / f"{mid}.jpg").read_bytes()[:2] != b"\xff\xd8":
            (obra / "web" / f"{mid}.jpg").unlink(missing_ok=True)
        meta = json.loads((obra / "out/meta.json").read_text())
        if not isinstance(meta, dict):
            raise NoValido("El archivo no es un partido de Pizarra")
        meta.update(video=f"{mid}.mp4", video_path=f"uploads/{mid}.mp4")
        if "camera_flow" in meta:
            meta["camera_flow"] = f"output/{mid}/camera_flow.npz"
        (obra / "out/meta.json").write_text(json.dumps(meta, ensure_ascii=False))
        with z.open(video) as f, (obra / "video.mp4").open("wb") as g:
            shutil.copyfileobj(f, g, 1 << 20)
        with (obra / "video.mp4").open("rb") as f:
            if f.read(12)[4:8] != b"ftyp":
                raise NoValido("El vídeo del archivo no se puede leer")
        m = dict({k: v for k, v in ficha.items() if k in FICHA}, id=mid, demo=False, status="ready", stage=None, progress=1.0, imported=True)
        m.setdefault("title", mid)
        if not isinstance(m.get("teams"), dict) or not all(isinstance(m["teams"].get(k), dict) for k in "AB"):
            raise NoValido("El archivo no es un partido de Pizarra")
        for k in "AB":
            if not re.match(r"^#[0-9a-fA-F]{6}$", str(m["teams"][k].get("color", ""))):
                m["teams"][k]["color"] = "#3b82f6" if k == "A" else "#ef4444"
        return _colocar(mid, m, cuaderno, obra, r)
    finally:
        shutil.rmtree(obra, ignore_errors=True)


def _colocar(mid: str, m: dict, cuaderno: dict, obra: Path, r: dict) -> dict:
    puestos: list[Path] = []
    orig = r["video"].with_name(f"{mid}.orig.mp4")
    try:
        r["video"].parent.mkdir(exist_ok=True)
        puestos.append(r["video"]); (obra / "video.mp4").replace(r["video"])
        puestos.append(orig)                               # el original hace falta para volver a analizar; en APFS no ocupa
        if subprocess.run(["cp", "-cp", str(r["video"]), str(orig)], capture_output=True).returncode:
            shutil.copy2(r["video"], orig)
        shutil.rmtree(r["out"], ignore_errors=True)       # restos de un partido que ya no está en la biblioteca
        puestos.append(r["out"]); (obra / "out").replace(r["out"])
        for p in (obra / "web").iterdir():
            puestos.append(r["web"] / p.name); p.replace(r["web"] / p.name)
        enlace = r["web"] / f"{mid}.mp4"
        puestos.append(enlace); enlace.unlink(missing_ok=True); enlace.symlink_to(r["video"].resolve())
        with biblioteca.editar() as ms:
            if any(x["id"] == mid for x in ms):
                raise FileExistsError("Este partido ya está en la biblioteca")
            ms.append(m)
    except BaseException:
        for p in puestos:
            shutil.rmtree(p) if p.is_dir() and not p.is_symlink() else p.unlink(missing_ok=True)
        raise
    try:                                                   # notas raras: el partido entra igual, sin ellas
        biblioteca.guardar_cuaderno(dict(books={k: v for k, v in cuaderno.get("books", {}).items() if k.split("|")[0] == mid},
                                         reviews={k: v for k, v in cuaderno.get("reviews", {}).items() if k == mid},
                                         players=[p for p in cuaderno.get("players", []) if str(p.get("scope", "")).startswith(f"match:{mid}:")]))
    except (ValueError, AttributeError, TypeError) as e:
        print(f"cuaderno importado: {e}", flush=True)
    return m
