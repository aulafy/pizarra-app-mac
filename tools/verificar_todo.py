"""Un comando que lo prueba todo. Si algo falla, no se construye la app (desktop/build_bundle.py lo comprueba).

  .venv/bin/python tools/verificar_todo.py --datos REPO_CON_PARTIDOS --partidos BUENO CASI_SIN_DATOS NO_F11 --corto ID_CORTO

Trabaja con copias aisladas en una carpeta temporal: nunca toca los partidos de verdad. Tarda una hora larga; con --rapido
(sin páginas ni análisis) unos 2 minutos, pero entonces no cuenta como examen completo.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
S = ROOT / ".claude/skills/pizarra-componentes/scripts"
SELLO = ROOT / "output" / ".verificado.json"


def _git(*a: str) -> str:
    return subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True).stdout.strip()


def consta() -> str | None:
    """None si el código de ahora mismo ha pasado el examen completo; si no, por qué no."""
    if _git("status", "--porcelain", "--untracked-files=no"):
        return "hay cambios sin guardar en git"
    try:
        d = json.loads(SELLO.read_text())
    except (OSError, ValueError):
        return "no consta el examen completo"
    return None if d.get("commit") == _git("rev-parse", "HEAD") and d.get("bien") is True else "el examen es de otra versión o falló"


def _puerto() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Examen:
    def __init__(self, carpeta: Path):
        self.carpeta, self.filas = carpeta, []

    def paso(self, nombre: str, cmd: list, cuenta: str | None = None, cwd: Path = ROOT, **kw) -> bool:
        print(f"…  {nombre}", flush=True)
        t = time.time()
        r = subprocess.run([str(c) for c in cmd], cwd=cwd, capture_output=True, text=True, **kw)
        salida = r.stdout + r.stderr
        (self.carpeta / (re.sub(r"\W+", "_", nombre) + ".log")).write_text(salida)
        dice = re.findall(cuenta, salida) if cuenta else []
        # sin la línea de recuento no ha terminado: no vale como bueno aunque el código de salida sea 0
        bien = r.returncode == 0 and (not cuenta or bool(dice))
        self.filas.append(dict(nombre=nombre, bien=bien, dice=dice[-1] if dice else "", s=round(time.time() - t)))
        print(f"{'bien ' if bien else 'FALLA'}  {nombre}  {dice[-1] if dice else ''}  ({time.time() - t:.0f} s)", flush=True)
        if not bien:
            print("\n".join(x for x in salida.splitlines() if "FALLA" in x or "Error" in x)[-1500:] or salida[-1500:], flush=True)
        return bien


class Copia:
    """with Copia(...) as c: servidor en marcha sobre una copia aislada."""

    def __init__(self, dest: Path, a, partidos: list[str]):
        self.dest, self.a, self.partidos, self.puerto = dest, a, partidos, _puerto()
        self.url = f"http://127.0.0.1:{self.puerto}"

    def __enter__(self):
        subprocess.run([sys.executable, S / "copia_aislada.py", self.dest, "--codigo", ROOT, "--datos", self.a.datos, "--partidos", *self.partidos],
                       check=True, capture_output=True, text=True)
        self.log = (self.dest / "servidor.log").open("w")
        self.p = subprocess.Popen([sys.executable, "-W", "ignore", "serve.py", str(self.puerto)], cwd=self.dest, stdout=self.log, stderr=subprocess.STDOUT,
                                  env=dict(os.environ, PIZARRA_SIN_AVISOS="1", PIZARRA_AUTO_NUMBERS="0", PIZARRA_MODELS_URL="http://127.0.0.1:9/"))
        for _ in range(150):
            try:
                urllib.request.urlopen(self.url + "/api/version", timeout=2).read()
                return self
            except OSError:
                if self.p.poll() is not None:
                    break
                time.sleep(0.2)
        self.p.kill()
        raise RuntimeError("el servidor no arranca: " + (self.dest / "servidor.log").read_text()[-500:])

    def __exit__(self, *e):
        self.p.terminate()
        try:
            self.p.wait(5)
        except subprocess.TimeoutExpired:
            self.p.kill()
        self.log.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datos", type=Path, default=ROOT); ap.add_argument("--partidos", nargs="+", required=True)
    ap.add_argument("--corto", help="partido corto con los puntos del campo marcados (para analizar de verdad)")
    ap.add_argument("--rapido", action="store_true"); ap.add_argument("--carpeta", type=Path)
    a = ap.parse_args()
    if not a.rapido and not a.corto:
        ap.error("el examen completo necesita --corto")
    commit, sucio = _git("rev-parse", "HEAD"), bool(_git("status", "--porcelain", "--untracked-files=no"))
    base = a.carpeta or Path(tempfile.mkdtemp(prefix="pizarra-examen-"))
    base.mkdir(parents=True, exist_ok=True)
    print(f"Registros en {base}\n")
    x, py, n = Examen(base), sys.executable, r"(\d+ (?:de \d+ comprobaciones )?bien, 0 fallan)"
    x.paso("pruebas de reglas e interfaz", [py, ROOT / "tests/pasar.py"], n)
    x.paso("todo componente tiene ficha", [py, S / "cobertura.py"], r"(Todo tiene ficha)")
    x.paso("todo está en inglés", ["node", "tools/i18n_extract.cjs"], r"^(0 sin traducir)")
    pub = base / "publica"
    if x.paso("edición pública: se genera", [py, "tools/publish_public.py", pub, "--publicar-nuevos"], r"(\d+ archivos copiados)"):
        x.paso("edición pública: sus pruebas", [py, "tests/pasar.py"], n, cwd=pub)
    with Copia(base / "servidor", a, a.partidos) as c:
        x.paso("servidor", [py, S / "verificar_api.py", "--url", c.url, "--copia", c.dest, "--partido", a.partidos[-1], "--pdf"], n)
    if not a.rapido:
        with Copia(base / "paginas", a, a.partidos) as c:
            for p in a.partidos:
                x.paso(f"páginas de {p}", ["node", S / "verificar_web.mjs", "--url", c.url, "--partido", p, "--capturas", base / f"capturas_{p}", "--puerto", _puerto()], n)
        with Copia(base / "cola", a, [a.corto, a.partidos[0]]) as c:
            x.paso("analizar, cancelar, recuperar y borrar", [py, S / "verificar_cola.py", "--url", c.url, "--copia", c.dest, "--partido", a.corto, "--otro", a.partidos[0]], n)
    bien = all(f["bien"] for f in x.filas)
    print("\n" + "\n".join(f"{'bien ' if f['bien'] else 'FALLA'}  {f['nombre']}  {f['dice']}" for f in x.filas))
    if not a.rapido and not sucio and commit == _git("rev-parse", "HEAD"):
        SELLO.parent.mkdir(exist_ok=True)
        SELLO.write_text(json.dumps(dict(commit=commit, bien=bien, cuando=datetime.now().isoformat(timespec="seconds"), pasos=x.filas), ensure_ascii=False, indent=1))
    elif bien and not a.rapido:
        print("\nTodo bien, pero había cambios sin guardar en git: no cuenta para construir la app.")
    for c in ("publica", "servidor", "paginas", "cola"):      # copias: clones sin más valor que el examen
        if bien and not a.carpeta:
            shutil.rmtree(base / c, ignore_errors=True)
    sys.exit(not bien)


if __name__ == "__main__":
    main()
