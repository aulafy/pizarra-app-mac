"""Nombres puestos a mano tras volver a analizar (analytics/manual_names.py)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analytics.manual_names import remap  # noqa: E402


def test_remap_follows_box_and_sets_aside_lost():
    tracks = [{"label": "A01"}, {"label": "A02"}, {"label": "B01"}]
    boxes = [[] for _ in range(100)]
    boxes[50] = [[0, 100, 100, 140, 200], [1, 400, 100, 440, 200]]
    boxes[62] = [[2, 700, 100, 740, 200]]
    players = {"A07": "9 Javi", "A09": "Pedro", "B03": "Luis", "A20": "sin recuadro"}
    refs = {"A07": [50, 402, 102, 441, 199],                 # ahora es A02
            "A09": [50, 900, 100, 940, 200],                 # nadie ahí: se aparta
            "B03": [55, 701, 101, 741, 201]}                 # en el fotograma 62 (cercano)
    out, out_ref, lost, changes = remap(players, refs, boxes, tracks)
    assert out == {"A02": "9 Javi", "B01": "Luis", "A20": "sin recuadro"}
    assert set(out_ref) == {"A02", "B01"} and "A09" in lost
    assert ("A07", "A02", "9 Javi") in changes and ("A09", None, "Pedro") in changes


def test_parejas_y_momentos_siguen_a_lo_suyo():
    from analytics.manual_names import remap_momentos, remap_parejas
    tracks = [{"label": "A01"}, {"label": "A02"}]
    boxes = [[] for _ in range(60)]
    boxes[10] = [[0, 0, 0, 40, 100]]; boxes[40] = [[1, 200, 0, 240, 100]]
    ref = [[10, 1, 0, 41, 100], [40, 201, 0, 241, 100]]
    out, refs = remap_parejas(["A7|A9", "B1|B2"], {"A7|A9": ref}, boxes, tracks)
    assert out == ["A01|A02", "B1|B2"] and refs == {"A01|A02": ref}
    ms = [dict(id="equipo_partido-A-110", type="equipo_partido", team="A", start=110),
          dict(id="equipo_partido-A-400", type="equipo_partido", team="A", start=400)]
    v = remap_momentos({"equipo_partido-A-100": "ok", "equipo_partido-A-300": "ko", "equipo_partido-B-400": "ok"}, ms, 25)
    assert v == {"equipo_partido-A-110": "ok", "equipo_partido-A-300": "ko", "equipo_partido-B-400": "ok"}
