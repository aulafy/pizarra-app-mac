"""Comparar con GPS: con un reloj perfecto, el error tiene que salir casi cero aunque falten ratos en uno de los dos."""
import json
import math
import sys
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import gps_compare as G  # noqa: E402

FPS, INICIO = 25, datetime(2026, 12, 13, 11, 0, 0)


def camino(t):
    """Vueltas de 30 m de radio a un ritmo que cambia entre 1 y 5 m/s."""
    s = 3 * t - 20 * np.cos(t / 10) + 20
    return 50 + 30 * np.cos(s / 30), 34 + 30 * np.sin(s / 30)


def partido(d: Path, segundos: int, huecos=()):
    f = np.arange(segundos * FPS); f = f[~np.any([(f >= a * FPS) & (f < b * FPS) for a, b in huecos], axis=0)] if huecos else f
    x, y = camino(f / FPS); v = np.hypot(*(np.array(camino(f / FPS + .02)) - np.array(camino(f / FPS - .02)))) / .04 * 3.6
    (d / "output/m").mkdir(parents=True); (d / "web/data").mkdir(parents=True)
    pd.DataFrame(dict(frame=f, x=x, y=y, speed_kmh=v, estimated=False, label="A07")).to_csv(d / "output/m/tracks.csv", index=False)
    (d / "output/m/meta.json").write_text(json.dumps(dict(fps=FPS, profile=dict(format="f11"))))
    (d / "web/data/matches.json").write_text(json.dumps([dict(id="m", players={"A07": "Ana"})]))


def gpx(d: Path, desde: int, hasta: int) -> Path:
    """Reloj que graba del segundo `desde` al `hasta` del vídeo, un punto por segundo, con hora local."""
    pts = []
    for s in range(desde, hasta):
        x, y = camino(np.array(float(s)))
        lat, lon = 28.1 + math.degrees(float(y) / 6371000), -15.4 + math.degrees(float(x) / (6371000 * math.cos(math.radians(28.1))))
        pts.append(f'<trkpt lat="{lat:.9f}" lon="{lon:.9f}"><time>{(INICIO + timedelta(seconds=s)).isoformat()}</time></trkpt>')
    f = d / "r.gpx"; f.write_text("<gpx><trk><trkseg>" + "".join(pts) + "</trkseg></trk></gpx>"); return f


def comparar(segundos, desde, hasta, huecos=(), quien="Ana", inicio="11:00:00"):
    with tempfile.TemporaryDirectory() as t:
        d = Path(t); partido(d, segundos, huecos); antes, G.ROOT = G.ROOT, d
        try:
            return G.compare("m", quien, gpx(d, desde, hasta), inicio)
        finally:
            G.ROOT = antes


# El GPS se suaviza 5 s para quitarle el ruido, y eso recorta las curvas: con vueltas de 30 m, un 2 %. De ahí el margen.
def test_reloj_perfecto():
    r = comparar(600, -60, 660)
    assert abs(r["distance_error_pct"]) < 2.5 and abs(r["top_error_kmh"]) < 1, r


def test_el_reloj_solo_cubre_la_mitad():
    r = comparar(600, 0, 300)                               # antes: +100 % de error con un reloj perfecto
    assert r["seconds_compared"] <= 300 and abs(r["distance_error_pct"]) < 2.5, r


def test_pizarra_pierde_al_jugador_a_ratos():
    r = comparar(600, -60, 660, huecos=[(a + .4, a + 7.7) for a in range(0, 600, 15)])
    assert abs(r["distance_error_pct"]) < 2.5, r


def test_si_no_coinciden_lo_dice():
    for caso in (dict(desde=2000, hasta=2600), dict(desde=0, hasta=40)):
        try:
            comparar(600, **caso)
        except SystemExit as e:
            assert "apenas coinciden" in str(e)
        else:
            raise AssertionError("tenía que avisar")


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
    print("gps: OK")
