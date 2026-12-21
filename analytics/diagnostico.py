"""«Copiar diagnóstico»: lo que hace falta para ayudar a un club sin pedirle que busque archivos.

Es un texto corto: versión, Mac, modelos, espacio y el final del registro del último fallo. No lleva nombres de equipos,
de jugadores ni de partidos, ni la carpeta personal del usuario. Solo se copia: no se envía a ningún sitio.
"""
from __future__ import annotations

import platform
import re
import shutil
import subprocess
from collections import Counter
from pathlib import Path


def _sysctl(k: str) -> str:
    try:
        return subprocess.run(["sysctl", "-n", k], capture_output=True, text=True, timeout=5).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def privados(partidos: list[dict]) -> list[str]:
    """Lo que escribió el usuario en las fichas: se quita del texto esté donde esté."""
    out: set[str] = set()

    def todo(x):
        if isinstance(x, dict):
            for v in x.values():
                todo(v)
        elif isinstance(x, list):
            for v in x:
                todo(v)
        elif isinstance(x, str) and len(x.strip()) >= 3 and not re.fullmatch(r"#[0-9a-fA-F]{6}|[\d\s:.,/-]+", x.strip()):
            out.add(x.strip())
    for m in partidos:
        todo([m.get(k) for k in ("title", "competition", "venue", "credit", "filename", "players", "players_ref", "players_lost", "roster", "context")])
        todo([(m.get("teams") or {}).get(k, {}).get("name") for k in ("A", "B")])
        todo([p.get("name") for p in m.get("parts") or []])
    return sorted(out, key=len, reverse=True)


def limpiar(txt: str, partidos: list[dict]) -> str:
    for s in privados(partidos):
        txt = re.sub(rf"(?<!\w){re.escape(s)}(?!\w)", "[nombre]", txt, flags=re.I)
    txt = txt.replace(str(Path.home()), "~")
    txt = re.sub(r"/(Users|Volumes|home)/[^/\s\"']+", "~", txt)
    return re.sub(r"[\w.+-]+@[\w-]+\.[\w.]+", "[correo]", txt)


def _cola(f: Path, n: int = 25) -> str:
    try:
        with f.open("rb") as h:
            h.seek(max(0, f.stat().st_size - 20_000))
            t = h.read().decode("utf-8", "replace").replace("\r\n", "\n")      # registros escritos en Windows
    except OSError:
        return ""
    # las barras de progreso se reescriben con \r: solo interesa cómo quedó cada una
    lineas = [ln.split("\r")[-1].rstrip() for ln in t.split("\n")]
    return "\n".join([ln[:300] for ln in lineas if ln.strip()][-n:])


def texto(raiz: Path, partidos: list[dict], version: str, edicion: str, modelos: dict) -> str:
    libre = shutil.disk_usage(raiz).free / 1e9
    ram = int(_sysctl("hw.memsize") or 0) / 2 ** 30
    L = [f"Pizarra {version} ({edicion})", f"macOS {platform.mac_ver()[0] or platform.platform()} · {_sysctl('machdep.cpu.brand_string') or platform.machine()} · {ram:.0f} GB de memoria · Python {platform.python_version()}",
         f"Disco libre: {libre:.0f} GB", "Modelos: " + ", ".join(f"{i['id']} {'sí' if i['ok'] else 'NO'}" for i in modelos["items"]),
         "Partidos: " + (", ".join(f"{n} {k}" for k, n in Counter(m.get("status") or "?" for m in partidos if not m.get("demo")).items()) or "ninguno")]
    fallos = [m for m in partidos if m.get("error") or m.get("analysis_error") or m.get("calib_error") or m.get("numbers_error")]
    for m in fallos[-3:]:
        L += ["", f"Fallo en {m['id']} · vídeo de {(m.get('seconds') or 0) / 60:.0f} min · {(m.get('profile') or {}).get('format', '?')}"
              + (f" · {len(m['parts'])} archivos" if m.get("parts") else "")]
        L += [f"  {k}: {m[k]}" for k in ("status", "stage", "error", "analysis_error", "calib_error", "numbers_error") if m.get(k)]
        ext = "calib.log" if m.get("calib_error") else "numbers.log" if m.get("numbers_error") and not m.get("error") else "log"
        fin = _cola(raiz / "output" / f"{m['id']}.{ext}")
        if fin:
            L += ["  registro:", *("    " + x for x in fin.split("\n"))]
    if not fallos:
        L.append("Ningún partido con fallos")
    return limpiar("\n".join(L), partidos)
