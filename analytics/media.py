"""ffmpeg sin depender de Homebrew: el del sistema si lo hay; si no, el que trae el paquete imageio-ffmpeg (va dentro
de la app). Y lo que antes se preguntaba a ffprobe (duración, códec, tamaño, fps) se lee de lo que imprime
«ffmpeg -i», que existe en cualquier ffmpeg.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def ffmpeg_exe() -> str:
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:  # noqa: BLE001
        return "ffmpeg"


def ensure_on_path() -> None:
    """Que «ffmpeg» funcione en los programas que lanza Pizarra: si no está en el PATH, un enlace al de la app en
    ~/Library/Application Support/Pizarra/bin, añadido al PATH de este proceso (lo heredan los hijos)."""
    if shutil.which("ffmpeg"):
        return
    exe = ffmpeg_exe()
    if exe == "ffmpeg" or not Path(exe).exists():
        return
    bindir = Path.home() / "Library" / "Application Support" / "Pizarra" / "bin"
    bindir.mkdir(parents=True, exist_ok=True)
    link = bindir / "ffmpeg"
    if link.is_symlink() or link.exists():
        if os.path.realpath(link) != os.path.realpath(exe):
            link.unlink()
    if not link.exists():
        link.symlink_to(exe)
    os.environ["PATH"] = f"{bindir}{os.pathsep}{os.environ.get('PATH', '')}"


def probe(path: Path | str) -> dict:
    """{duration, codec, pix_fmt, width, height, fps} del primer vídeo, a partir de «ffmpeg -i» (o vacío)."""
    try:
        err = subprocess.run([ffmpeg_exe(), "-hide_banner", "-i", str(path)], capture_output=True, text=True,
                             timeout=60).stderr
    except Exception:  # noqa: BLE001
        return {}
    out: dict = {}
    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", err)
    if m:
        out["duration"] = int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3])
    v = re.search(r"Stream #\S+.*?: Video: (\w+)[^,]*,\s*(\w+)", err)
    if v:
        out["codec"], out["pix_fmt"] = v[1], v[2]
        line = err[v.start(): err.find("\n", v.start())]
        wh = re.search(r"(\d{2,5})x(\d{2,5})", line)
        if wh:
            out["width"], out["height"] = int(wh[1]), int(wh[2])
        fps = re.search(r"([\d.]+) fps", line) or re.search(r"([\d.]+) tbr", line)
        if fps:
            out["fps"] = float(fps[1])
    return out
