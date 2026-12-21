"""Guardado de la biblioteca de partidos y del cuaderno del entrenador.

Lo usan a la vez el servidor (serve.py) y la exportación (export_web.py), que es otro proceso. Cada cambio lee, modifica
y escribe con el archivo cerrado a los demás, y sustituye el anterior de golpe: nadie lee un archivo a medias ni pisa lo
que otro acaba de guardar.

  web/data/matches.json    lista de partidos y sus fichas
  web/data/cuaderno.json   {books: {"<partido>|<A|B>": {...}}, players: [...], reviews: {"<partido>": {clave: voto}}}
  copias/AAAA-MM-DD.zip    copia diaria de los dos (y de las marcas de calibración); quedan las CONSERVAR más recientes

Si un archivo no se puede leer, se aparta (*.ilegible-…) y se recupera de la copia más reciente que esté bien.
"""
from __future__ import annotations

import fcntl
import json
import os
import re
import tempfile
import zipfile
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "web" / "data"
COPIAS = ROOT / "copias"
CONSERVAR = 14
PARTIDOS, CUADERNO = "matches.json", "cuaderno.json"
VACIO = {PARTIDOS: list, CUADERNO: lambda: dict(books={}, players=[], reviews={})}
AVISOS: list[str] = []                                     # recuperaciones hechas en esta sesión (la web las enseña)


@contextmanager
def cerrojo():
    """Uno cada vez, entre hilos y entre procesos. No se puede anidar."""
    DATA.mkdir(parents=True, exist_ok=True)
    with (DATA / ".biblioteca.lock").open("w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def _valido(nombre: str, d) -> bool:
    if nombre == PARTIDOS:
        return isinstance(d, list) and all(isinstance(m, dict) and m.get("id") for m in d)
    return isinstance(d, dict) and isinstance(d.get("books"), dict)


def _leer(nombre: str):
    p = DATA / nombre
    if not p.exists():
        return VACIO[nombre]()
    try:
        d = json.loads(p.read_text())
        if _valido(nombre, d):
            return d
    except ValueError:
        pass
    return _recuperar(nombre)


def _recuperar(nombre: str):
    p = DATA / nombre
    for z in sorted(COPIAS.glob("*.zip"), reverse=True):
        try:
            with zipfile.ZipFile(z) as f:
                d = json.loads(f.read(nombre))
        except (OSError, KeyError, ValueError, zipfile.BadZipFile):
            continue
        if _valido(nombre, d):
            p.replace(p.with_name(f"{p.stem}.ilegible-{datetime.now():%Y%m%d_%H%M%S}.json"))
            _escribir(nombre, d)
            AVISOS.append(f"{'La lista de partidos estaba dañada' if nombre == PARTIDOS else 'El cuaderno estaba dañado'} y se ha "
                          f"recuperado de la copia del {'/'.join(reversed(z.stem.split('-')))}.")
            return d
    raise RuntimeError(f"{p.name} está dañado y no hay ninguna copia buena en {COPIAS}")


def _escribir(nombre: str, d) -> None:
    fd, tmp = tempfile.mkstemp(dir=DATA, prefix=f".{nombre}.")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(json.dumps(d, indent=2 if nombre == PARTIDOS else None, ensure_ascii=False))
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, 0o644)
        os.replace(tmp, DATA / nombre)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def leer(nombre: str = PARTIDOS):
    with cerrojo():
        return _leer(nombre)


@contextmanager
def editar(nombre: str = PARTIDOS):
    """with editar() as partidos: …   Al salir se guarda. Si hay un error dentro, no se guarda nada."""
    with cerrojo():
        d = _leer(nombre)
        yield d
        _escribir(nombre, d)


# ---------------- cuaderno del entrenador ----------------
CLAVE = re.compile(r"^[\w-]+\|[AB]$")


def guardar_cuaderno(cambio: dict) -> None:
    """Une lo que llega con lo guardado: un cuaderno por partido y lado, un jugador por id y un voto por pase."""
    books, players, reviews = cambio.get("books", {}), cambio.get("players", []), cambio.get("reviews", {})
    if not (isinstance(books, dict) and isinstance(players, list) and isinstance(reviews, dict)):
        raise ValueError("Cuaderno no válido")
    if any(not CLAVE.match(k) or not isinstance(v, dict) for k, v in books.items()):
        raise ValueError("Cuaderno no válido: partido o lado desconocido")
    if any(not isinstance(p, dict) or not p.get("id") or not p.get("name") for p in players):
        raise ValueError("Cuaderno no válido: jugador sin nombre")
    if any(not re.match(r"^[\w-]+$", k) or not isinstance(v, dict) or any(x not in (0, 1, 2, 3, 4) for x in v.values())
           for k, v in reviews.items()):
        raise ValueError("Cuaderno no válido: revisión de pases")
    with cerrojo():
        ids = {m["id"] for m in _leer(PARTIDOS)}           # un partido borrado no vuelve por una pestaña abierta
        c = _leer(CUADERNO)
        c.setdefault("players", []); c.setdefault("reviews", {})
        c["books"].update({k: v for k, v in books.items() if k.split("|")[0] in ids})
        por_id = {p["id"]: p for p in c["players"]}
        por_id.update({p["id"]: p for p in players})
        c["players"] = list(por_id.values())
        for mid, votos in reviews.items():
            if mid in ids:
                c["reviews"].setdefault(mid, {}).update(votos)
        _escribir(CUADERNO, c)


def borrar_del_cuaderno(mid: str) -> None:
    with editar(CUADERNO) as c:
        for k in [k for k in c["books"] if k.split("|")[0] == mid]:
            del c["books"][k]
        c.get("reviews", {}).pop(mid, None)
        c["players"] = [p for p in c.get("players", []) if not str(p.get("scope", "")).startswith(f"match:{mid}:")]


# ---------------- copia diaria ----------------
def copiar(hoy: str | None = None) -> Path | None:
    """Copia del día. Solo guarda archivos que se leen bien, así que nunca sustituye una copia buena por una dañada."""
    hoy = hoy or f"{datetime.now():%Y-%m-%d}"
    COPIAS.mkdir(parents=True, exist_ok=True)
    dst = COPIAS / f"{hoy}.zip"
    with cerrojo():
        partidos, cuaderno = _leer(PARTIDOS), _leer(CUADERNO)
    if not partidos and dst.exists():                      # biblioteca vacía: no tapar la copia que ya hay
        return dst
    tmp = dst.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(PARTIDOS, json.dumps(partidos, ensure_ascii=False, indent=2))
        z.writestr(CUADERNO, json.dumps(cuaderno, ensure_ascii=False))
        marcas = ROOT / "web" / "dataset" / "labels.json"
        if marcas.exists():
            z.write(marcas, "labels.json")
    tmp.replace(dst)
    for viejo in sorted(COPIAS.glob("????-??-??.zip"))[:-CONSERVAR]:
        viejo.unlink()
    return dst
