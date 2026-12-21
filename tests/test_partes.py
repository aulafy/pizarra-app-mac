"""Un partido en varios vídeos: orden, unión, corte del seguimiento y cambio de campo."""
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import serve  # noqa: E402
from analytics import partes, roles, tactics  # noqa: E402
from analytics.media import ensure_on_path, probe  # noqa: E402

ensure_on_path()


def video(p: Path, s=2, tam="640x360", fps=25, extra=()):
    subprocess.run(["ffmpeg", "-y", "-f", "lavfi", "-i", f"testsrc=size={tam}:rate={fps}:duration={s}", "-pix_fmt", "yuv420p", "-c:v", "libx264", *extra, str(p)],
                   check=True, capture_output=True)


def unir(t: Path, *ps):
    serve.set_progress = lambda *a, **k: visto.append(a[2]); visto = []
    serve.TRABAJO = t / "trabajo.json"
    serve.RUN.update(cancel=False)
    ini = serve.unir("p1", list(ps), t / "x.mp4")
    assert visto == sorted(visto) and not list(t.glob("p1.trozo*"))
    return ini, probe(t / "x.mp4")


def test_iguales_se_unen_sin_recodificar():
    with tempfile.TemporaryDirectory() as d:
        t = Path(d); video(t / "a.mp4"); video(t / "b.mp4", 3)
        ini, i = unir(t, t / "a.mp4", t / "b.mp4")
        assert ini == [0, 50] and abs(i["duration"] - 5) < 0.1


def test_distintos_toman_el_tamano_del_primero():
    with tempfile.TemporaryDirectory() as d:
        t = Path(d); video(t / "a.mp4"); video(t / "b.mov", 2, "480x480", 50); video(t / "c.mkv", 1, "1280x720", 30)
        ini, i = unir(t, t / "a.mp4", t / "b.mov", t / "c.mkv")
        assert ini == [0, 50, 100] and (i["width"], i["height"], i["fps"]) == (640, 360, 25) and abs(i["duration"] - 5) < 0.15


def test_un_archivo_que_no_es_video():
    with tempfile.TemporaryDirectory() as d:
        t = Path(d); video(t / "a.mp4"); (t / "b.mp4").write_bytes(b"nada")
        try:
            unir(t, t / "a.mp4", t / "b.mp4")
        except RuntimeError as e:
            assert "convertir" in str(e) and not list(t.glob("p1.trozo*"))
        else:
            raise AssertionError


def test_originales_en_orden():
    with tempfile.TemporaryDirectory() as d:
        t = Path(d)
        for n in ("p1.orig.mp4", "p1.orig.10.mov", "p1.orig.2.mp4", "p1.mp4", "p12.orig.mp4", "p1.orig_x.mp4"):
            (t / n).write_text("")
        assert [p.name for p in partes.originales(t, "p1")] == ["p1.orig.mp4", "p1.orig.2.mp4", "p1.orig.10.mov"]


META = dict(parts=[dict(half=1, frame=0), dict(half=1, frame=3000), dict(half=2, frame=7000), dict(half=2, frame=9000)])


def jugadas(cambio: int, n=12000):
    """Once contra once: A defiende x=0 hasta el cambio y x=105 después."""
    filas = []
    for f in range(0, n, 25):
        s = 1 if f < cambio else -1
        for eq, lado in (("A", s), ("B", -s)):
            for j in range(10):
                x = 30 + 3 * j
                filas.append((f, f"{eq}{j}", eq, "player", x if lado > 0 else 105 - x, 5 + 6 * j, False))
            filas.append((f, f"{eq}p", eq, "goalkeeper", 4 if lado > 0 else 101, 34, False))
    return pd.DataFrame(filas, columns=["frame", "track_id", "team_label", "role", "x", "y", "estimated"])


def test_el_cambio_de_campo_es_el_fotograma_exacto():
    class Campo:
        length, width = 105.0, 68.0
    tr = jugadas(7000)
    assert partes.cortes(META) == [3000, 7000, 9000] and partes.segunda(META) == 7000
    partes.poner(META)
    try:
        fn = roles.direction_by_frame(tr, "A", Campo, 25)
        assert fn.split == 7000 and [fn(f) for f in (0, 6999, 7000, 11999)] == [1, 1, -1, -1]
        d = tactics._directions(tr, 12000, 25)
        assert (d[:7000, 0] == 1).all() and (d[7000:, 0] == -1).all() and (d[:, 1] == -d[:, 0]).all()
    finally:
        partes.poner({})


def test_sin_partes_todo_sigue_igual():
    for m in ({}, dict(parts=None), dict(parts=[dict(half=1, frame=0)]), dict(parts=[dict(half=1, frame=0), dict(half=1, frame=50)])):
        partes.poner(m); assert partes.cambio() is None


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
    print("partes: OK")
