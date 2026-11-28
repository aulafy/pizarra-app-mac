"""Pruebas rápidas del perfil del partido y de los arreglos de la Fase 0 (sin vídeo).
Uso: .venv/bin/python tests/test_profile.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analytics import fixedcal, metrics as M, phases, profile as P, tactics  # noqa: E402


def test_f11_sin_cambios():
    d = P.DEFAULT
    assert (d.length, d.width, d.box_depth, d.box_width, d.post) == (105.0, 68.0, 16.5, 40.32, 3.66)
    assert tactics.use_pitch(d) == tactics.TH_F11
    assert phases.use_pitch(d) == phases.TH_F11
    assert len(fixedcal.segments_for(d)) == 17


def test_formatos():
    f7 = P.from_profile({"format": "f7"})
    assert (f7.length, f7.width, f7.players) == (60.0, 40.0, 7)
    th = tactics.use_pitch(f7)
    assert th["min_visible_line"] < 9 and th["min_visible"] < 7         # en fútbol 7 no se ve a 9 jugadores de campo
    assert phases.use_pitch(f7)["static_min_visible"] == 3
    sala = P.from_profile({"format": "sala"})
    assert sala.goal_area_depth == 0 and len(fixedcal.segments_for(sala)) == 11   # sala: sin área pequeña
    tactics.use_pitch(P.DEFAULT); phases.use_pitch(P.DEFAULT)


def test_medidas_reales_y_validacion():
    p = P.from_profile({"format": "f11", "length": "98", "width": "62", "age_group": "u14"})
    assert (p.length, p.width) == (98.0, 62.0) and p.high_kmh == 16.5 and p.sprint_kmh == 21.0
    q = P.from_profile({"length": 40, "width": 90})                     # largo y ancho al revés: se corrigen
    assert q.length == 90 and q.width == 40
    r = P.from_profile({"format": "raro", "length": "abc"})             # basura: valores por defecto
    assert (r.format, r.length) == ("f11", 105.0)
    assert P.from_meta({"pitch_m": [100, 64]}).length == 100            # partidos antiguos sin perfil


def test_posesion_caduca():
    fps, n = 25, 25 * 15
    fr = np.arange(n)
    tr = pd.DataFrame([dict(frame=f, x=10.0, y=10.0, label="A01", team_label="A", role="player", estimated=False) for f in fr]
                      + [dict(frame=f, x=50.0, y=10.0, label="B01", team_label="B", role="player", estimated=False) for f in fr])
    bx = np.where(fr < fps, 10.0, np.where(fr < 12 * fps, 30.0, 50.0))  # 1 s con A, 11 s sin nadie, luego B
    pos, ev = M.possession(tr, pd.DataFrame(dict(frame=fr, x=bx, y=10.0)), fps)
    assert (pos.possessor == "A01").sum() / fps <= 1 + M.POSSESSION_HOLD_S + 0.1
    assert pos.possessor.isna().sum() > 5 * fps and ev.empty           # sin dueño; y no es una pérdida


def test_posesion_sin_ver_balon():
    fps, n = 25, 25 * 12
    fr = np.arange(n)
    tr = pd.DataFrame([dict(frame=f, x=10.0, y=10.0, label="A01", team_label="A", role="player", estimated=False) for f in fr])
    bx = np.where(fr < fps, 10.0, np.nan)                               # 1 s con A y luego no se ve el balón 11 s
    pos, _ = M.possession(tr, pd.DataFrame(dict(frame=fr, x=bx, y=10.0)), fps)
    assert (pos.possessor == "A01").sum() >= n - M.POSSESSION_MIN_FRAMES  # no ver el balón no quita la posesión


def test_objeto_fijo():
    fps = 25
    rows = []
    for minute in range(5):                                             # algo quieto 3 s en 5 minutos distintos
        f0 = minute * 60 * fps
        rows += [dict(frame=f0 + i, x=30.0, y=67.0, x_px=1.0, y_px=1.0) for i in range(0, 3 * fps, 2)]
    rows += [dict(frame=10 * 60 * fps + i, x=0.3, y=0.2, x_px=1.0, y_px=1.0) for i in range(0, 10 * fps, 2)]   # córner: protegido
    out = M.clean_ball(pd.DataFrame(rows), fps)
    assert [30.0, 67.0] in out.attrs["ball_static_objects"]
    assert out.loc[out.x < 1, "x"].notna().all()                       # el balón del córner se queda


def test_datos_escasos_no_rompen():
    from analytics import shots
    fps = 25
    tr = pd.DataFrame([dict(frame=f, x=30.0 + i, y=20.0 + 3 * i, team_label="A", role="player", estimated=False,
                            track_id=i, label=f"A{i}") for f in range(0, 200) for i in range(5)])
    assert shots.kickoffs(tr, fps, 200) == []                           # sin equipo B: no falla


def test_puntos_calibracion_por_perfil():
    import json as _j
    ref = _j.loads((Path(__file__).resolve().parents[1] / "web/assets/landmarks.json").read_text())
    a = P.landmarks(P.DEFAULT)
    d = {p["id"]: (p["x"], p["y"]) for p in ref["points"]}
    assert all(abs(p["x"] - d[p["id"]][0]) < 1e-6 and abs(p["y"] - d[p["id"]][1]) < 1e-6 for p in a["points"])
    f7 = {p["id"]: p for p in P.landmarks(P.from_profile({"format": "f7"}))["points"]}
    assert f7["pb_l_ft"]["x"] == 12.0 and f7["c_br"]["x"] == 60.0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
