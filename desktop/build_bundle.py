"""Construye Pizarra.app autocontenida y su .dmg: Python, todas las librerías, ffmpeg y el código van dentro. Los
modelos NO: la app los descarga sola la primera vez (botón en la biblioteca), desde las Releases de GitHub.

Estructura:
  Pizarra.app/Contents/MacOS/Pizarra          lanzador
  Pizarra.app/Contents/Resources/python/      CPython 3.12 independiente (python-build-standalone) + librerías
  Pizarra.app/Contents/Resources/app/         código de la edición pública (como tools/publish_public.py)
Al abrir, el código se copia a ~/Library/Application Support/Pizarra/app (ahí van también partidos y modelos, que
sobreviven a las actualizaciones) y se arranca desde ahí.

Uso: .venv/bin/python desktop/build_bundle.py [--out dist] [--no-dmg] [--publico REPO] [--publicar-nuevos]
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VERSION = (ROOT / "VERSION").read_text().strip()        # versión de Pizarra (CHANGELOG.md)
BUILD = VERSION + "+" + time.strftime("%Y%m%d%H%M%S")   # cada compilación es distinta: la app instalada se actualiza aunque sea el mismo día


def run(cmd, **kw):
    print("·", " ".join(str(c) for c in cmd)[:160], flush=True)
    subprocess.run(cmd, check=True, **kw)


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=str(ROOT / "dist")); ap.add_argument("--no-dmg", action="store_true")
    ap.add_argument("--publico", default=str(ROOT.parent / "pizarra-public"), help="repositorio público: la app lleva lo mismo")
    ap.add_argument("--publicar-nuevos", action="store_true", help="incluir archivos que aún no son públicos (lo decide el autor)")
    ap.add_argument("--sin-verificar", action="store_true", help="construir aunque no conste el examen completo (solo para probar)")
    a = ap.parse_args()
    if not a.sin_verificar:                                  # una versión para clubes solo sale si lo ha pasado todo
        sys.path.insert(0, str(ROOT))
        from tools.verificar_todo import consta
        motivo = consta()
        if motivo:
            sys.exit(f"No se construye: {motivo}. Pasa antes tools/verificar_todo.py (o usa --sin-verificar solo para probar).")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    app = out / "Pizarra.app"
    if app.exists():
        shutil.rmtree(app)
    res = app / "Contents" / "Resources"
    (app / "Contents" / "MacOS").mkdir(parents=True)
    res.mkdir(parents=True)

    # 1. Python independiente (el que usa uv: python-build-standalone, se puede mover de carpeta)
    base = Path(os.path.realpath(ROOT / ".venv" / "bin" / "python")).parents[1]
    shutil.copytree(base, res / "python", symlinks=True)
    py = res / "python" / "bin" / "python3.12"
    for marker in (res / "python" / "lib" / "python3.12").glob("EXTERNALLY-MANAGED"):
        marker.unlink()

    # 2. Librerías: las del proyecto + ventana de la app + ffmpeg + lector de dorsales (MLX) + código de roboflow
    uv = shutil.which("uv") or str(Path.home() / ".local" / "bin" / "uv")
    run([uv, "pip", "install", "--python", str(py), "--break-system-packages", "-r", str(ROOT / "requirements.txt"),
         "pywebview", "imageio-ffmpeg", "mlx-vlm"])
    run([uv, "pip", "install", "--python", str(py), "--break-system-packages", "--no-deps", str(ROOT / "sports")])
    # fuera lo que no hace falta para ejecutar (cachés, pruebas de las librerías)
    for p in list((res / "python").rglob("__pycache__")) + list((res / "python").rglob("tests")):
        if p.is_dir() and "site-packages" in str(p) and p.name in ("__pycache__", "tests"):
            shutil.rmtree(p, ignore_errors=True)

    # 3. Código de la edición pública
    sys.path.insert(0, str(ROOT))
    try:
        from tools.publish_public import main as publish      # proyecto principal: se filtra la edición pública
        publish(res / "app", a.publicar_nuevos, Path(a.publico).expanduser())
    except ImportError:                                      # copia del repositorio público: ya es la edición pública
        files = subprocess.run(["git", "-C", str(ROOT), "ls-files", "--cached", "--others", "--exclude-standard"],
                               capture_output=True, text=True, check=True).stdout.splitlines()
        for f in files:
            dst = res / "app" / f
            dst.parent.mkdir(parents=True, exist_ok=True)
            if (ROOT / f).is_file():
                shutil.copy2(ROOT / f, dst)
    (res / "app" / ".version").write_text(BUILD + "\n")

    # 4. Icono, Info.plist y lanzador
    shutil.copy(Path.home() / "Applications" / "Pizarra.app" / "Contents" / "Resources" / "Pizarra.icns", res / "Pizarra.icns") \
        if (Path.home() / "Applications" / "Pizarra.app" / "Contents" / "Resources" / "Pizarra.icns").exists() else None
    (app / "Contents" / "Info.plist").write_text(f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleName</key><string>Pizarra</string>
  <key>CFBundleDisplayName</key><string>Pizarra</string>
  <key>CFBundleIdentifier</key><string>net.aulafy.pizarra</string>
  <key>CFBundleVersion</key><string>{time.strftime("%Y%m%d.%H%M")}</string>
  <key>CFBundleShortVersionString</key><string>{VERSION}</string>
  <key>CFBundleExecutable</key><string>Pizarra</string>
  <key>CFBundleIconFile</key><string>Pizarra</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>LSMinimumSystemVersion</key><string>13.0</string>
  <key>LSArchitecturePriority</key><array><string>arm64</string></array>
  <key>NSHighResolutionCapable</key><true/>
  <key>LSApplicationCategoryType</key><string>public.app-category.sports</string>
</dict></plist>
""")
    launcher = app / "Contents" / "MacOS" / "Pizarra"
    launcher.write_text("""#!/bin/zsh
# Pizarra: copia el código a ~/Library/Application Support/Pizarra/app (si es otra versión) y lo abre con el Python
# que va dentro de la app. Partidos, cuaderno, copias de seguridad, calibraciones, vídeos y modelos se quedan en esa
# carpeta y sobreviven a las actualizaciones (tests/test_actualizar_app.py).
R="$(cd "$(dirname "$0")/../Resources" && pwd)"
SUP="$HOME/Library/Application Support/Pizarra"
APP="$SUP/app"
mkdir -p "$APP" "$HOME/Library/Logs/Pizarra"
if [ "$(cat "$APP/.version" 2>/dev/null)" != "$(cat "$R/app/.version")" ]; then
  rsync -a --delete --exclude models --exclude output --exclude uploads --exclude copias --exclude web/data --exclude web/dataset "$R/app/" "$APP/"
fi
mkdir -p "$APP/web/data" "$APP/uploads" "$APP/output" "$APP/models"
[ -f "$APP/web/data/matches.json" ] || echo "[]" > "$APP/web/data/matches.json"
cd "$APP"
exec "$R/python/bin/python3.12" -W ignore desktop/pizarra_app.py 2>> "$HOME/Library/Logs/Pizarra/app.log"
""")
    launcher.chmod(0o755)
    # firma ad hoc: sin ninguna firma, macOS dice «está dañada» al abrir una app descargada y no ofrece
    # «Abrir igualmente»; con firma ad hoc sí (hasta tener la firma de Apple)
    run(["xattr", "-cr", str(app)])
    run(["codesign", "--force", "--deep", "--sign", "-", str(app)])
    run(["codesign", "--verify", "--deep", "--strict", str(app)])
    size = subprocess.run(["du", "-sh", str(app)], capture_output=True, text=True).stdout.split()[0]
    print(f"App: {app} ({size})", flush=True)

    # 5. .dmg con un acceso directo a Aplicaciones
    if not a.no_dmg:
        stage = out / "dmg"
        if stage.exists():
            shutil.rmtree(stage)
        stage.mkdir()
        run(["ditto", str(app), str(stage / "Pizarra.app")])
        (stage / "Aplicaciones").symlink_to("/Applications")
        dmg = out / "Pizarra.dmg"                      # nombre fijo: enlace directo …/releases/latest/download/Pizarra.dmg
        dmg.unlink(missing_ok=True)
        run(["hdiutil", "create", "-volname", "Pizarra", "-srcfolder", str(stage), "-ov", "-format", "ULMO", str(dmg)])
        shutil.rmtree(stage)
        print(f"DMG: {dmg} ({dmg.stat().st_size / 1e9:.2f} GB)", flush=True)


if __name__ == "__main__":
    main()
