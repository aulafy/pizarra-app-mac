"""Partido grabado en varios vídeos: dónde se unen y dónde empieza la segunda parte.

Lo normal en amateur son dos archivos (uno por parte) o los trozos en que parte la cámara. Pizarra los une en un solo
vídeo; en cada unión el seguimiento empieza de nuevo y, si se sabe dónde empieza la segunda parte, los equipos cambian de
campo justo ahí en vez de adivinarlo por los porteros.

meta["parts"] = [{"name", "half": 1|2, "frame": primer fotograma, "start_s"}]
"""
from __future__ import annotations

import re
from pathlib import Path

_cambio: int | None = None                                 # del partido que calcula este proceso


def cortes(meta: dict) -> list[int]:
    """Fotogramas donde empieza otro archivo."""
    return [int(p["frame"]) for p in (meta.get("parts") or [])[1:] if p.get("frame")]


def segunda(meta: dict) -> int | None:
    """Fotograma donde empieza la segunda parte, si se sabe."""
    ps = meta.get("parts") or []
    return next((int(p["frame"]) for a, p in zip(ps, ps[1:]) if p.get("frame") and a.get("half") == 1 and p.get("half") == 2), None)


def poner(meta: dict) -> None:
    global _cambio
    _cambio = segunda(meta)


def cambio() -> int | None:
    return _cambio


def originales(carpeta: Path, mid: str) -> list[Path]:
    """Archivos subidos de un partido, en orden: <id>.orig.mp4, <id>.orig.2.mp4…"""
    def n(p: Path) -> int:
        m = re.fullmatch(re.escape(mid) + r"\.orig(?:\.(\d+))?\.\w+", p.name)
        return int(m[1] or 1) if m else 0
    return sorted((p for p in carpeta.glob(f"{mid}.orig*") if n(p)), key=n)
