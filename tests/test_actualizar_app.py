"""Actualizar la app de Mac no puede borrar nada del usuario: se ejecuta la misma orden rsync del lanzador."""
import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEL_USUARIO = ["web/data/matches.json", "web/data/cuaderno.json", "web/data/p1.json", "web/dataset/index.json", "copias/2026-12-16.zip",
               "uploads/p1.orig.mp4", "output/p1/meta.json", "models/detector.pt"]


def test_la_actualizacion_conserva_lo_del_usuario():
    orden = re.search(r'^  (rsync .*)$', (ROOT / "desktop/build_bundle.py").read_text(), re.M).group(1)
    with tempfile.TemporaryDirectory() as t:
        r, app = Path(t) / "R", Path(t) / "APP"
        for f in ("app/serve.py", "app/web/index.html"):
            (r / f).parent.mkdir(parents=True, exist_ok=True); (r / f).write_text("código nuevo")
        for f in [*DEL_USUARIO, "serve.py", "analytics/viejo.py"]:
            (app / f).parent.mkdir(parents=True, exist_ok=True); (app / f).write_text("antes")
        subprocess.run(["/bin/zsh", "-c", orden], env={"R": str(r), "APP": str(app), "PATH": "/usr/bin:/bin"}, check=True)
        for f in DEL_USUARIO:
            assert (app / f).read_text() == "antes", f
        assert (app / "serve.py").read_text() == "código nuevo"
        assert not (app / "analytics/viejo.py").exists()       # el código retirado sí se quita


def test_los_datos_que_usa_el_servidor_estan_en_la_lista():
    """Si mañana se guarda algo en otra carpeta, hay que protegerla también."""
    bib = (ROOT / "analytics/biblioteca.py").read_text()
    assert 'COPIAS = ROOT / "copias"' in bib


if __name__ == "__main__":
    test_la_actualizacion_conserva_lo_del_usuario()
    test_los_datos_que_usa_el_servidor_estan_en_la_lista()
    print("actualizar la app: OK")
