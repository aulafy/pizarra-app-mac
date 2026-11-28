"""Estilo de juego de cada equipo: datos que piden los entrenadores, calculados con posiciones medidas.

  - Dominio territorial (field tilt): de la posesión que hay en el último tercio, qué parte es de cada equipo.
  - Entradas al último tercio y al área con el balón controlado.
  - Recuperaciones por zona (propio tercio / medio / rival) y recuperaciones altas.
  - PPDA: pases que el rival da en su 60 % del campo por cada acción defensiva (recuperación) nuestra en esa zona.
    Más bajo = presión más intensa.
  - Presión sobre el poseedor: distancia mediana del defensor más cercano al jugador con balón y proporción del
    tiempo con un defensor a menos de 3 m.
Todo solo con fotogramas medidos (con calibración válida). Los equipos atacan en una dirección fija por tramo
(se deduce de la posición de los porteros).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PRESS_M = 3.0
ENTRY_GAP_S = 3.0


def _att_x(x, d, L):
    """x en la dirección de ataque del equipo (0 = su portería, L = la rival). d: ±1 o array por fotograma."""
    d = np.asarray(d, float)
    return np.where(d > 0, x, L - x)


def compute(tracks: pd.DataFrame, ball: pd.DataFrame, possession: pd.DataFrame, events: pd.DataFrame,
            fps: float, pitch, directions: dict | None = None) -> dict:
    from .roles import direction_by_frame
    dfn = {t: direction_by_frame(tracks, t, pitch, fps) for t in ("A", "B")}
    L, W = pitch.length, pitch.width
    out = {}
    b = ball.set_index("frame")[["x", "y"]] if len(ball) else pd.DataFrame(columns=["x", "y"])
    poss = possession.set_index("frame")
    pf = poss.join(b, how="left")
    pf = pf[pf["team"].isin(["A", "B"]) & pf["x"].notna()]
    third = 2 * L / 3
    ft = {}
    for t in ("A", "B"):
        g = pf[pf["team"] == t]
        d = np.array([dfn[t](int(f)) for f in g.index])
        ax = _att_x(g["x"].to_numpy(float), d, L)
        ft[t] = int((ax >= third).sum())
        # entradas al último tercio y al área (con separación mínima entre entradas)
        frames = g.index.to_numpy()
        inside = ax >= third
        box = (ax >= L - pitch.box_depth) & (np.abs(g["y"].to_numpy(float) - W / 2) <= pitch.box_width / 2)
        def entries(mask):
            n, last = 0, -10 ** 9
            prev_f, prev_m = None, False
            for f, m in zip(frames, mask):
                contiguous = prev_f is not None and f - prev_f <= fps
                if m and not (prev_m and contiguous) and f - last > ENTRY_GAP_S * fps:
                    n += 1; last = f
                prev_f, prev_m = f, m
            return n
        out[t] = dict(final_third_entries=entries(inside), box_entries=entries(box))
    tot = ft["A"] + ft["B"]
    for t in ("A", "B"):
        out[t]["field_tilt_pct"] = round(100 * ft[t] / tot, 1) if tot else None
    # recuperaciones por zona y PPDA
    ev = events.copy() if events is not None and len(events) else pd.DataFrame(columns=["frame", "type", "team"])
    ev = ev.join(b, on="frame")
    for t in ("A", "B"):
        o = "B" if t == "A" else "A"
        rec = ev[(ev["type"] == "turnover") & (ev["team"] == o) & ev["x"].notna()]
        rx = _att_x(rec["x"].to_numpy(float), np.array([dfn[t](int(f)) for f in rec["frame"]]), L)
        zones = dict(own=int((rx < L / 3).sum()), middle=int(((rx >= L / 3) & (rx < third)).sum()), opponent=int((rx >= third).sum()))
        out[t]["recoveries"] = int(len(rec)); out[t]["recoveries_by_zone"] = zones
        # PPDA: pases del rival en SU 60 % (x de ataque del rival < 0,6 L) / nuestras recuperaciones en esa zona
        opp_passes = ev[(ev["type"] == "pass") & (ev["team"] == o) & ev["x"].notna()]
        opp_ax = _att_x(opp_passes["x"].to_numpy(float), np.array([dfn[o](int(f)) for f in opp_passes["frame"]]), L)
        n_pass = int((opp_ax < 0.6 * L).sum())
        n_def = int((rx >= 0.4 * L).sum())                 # nuestras recuperaciones en el 60 % del rival
        out[t]["ppda"] = round(n_pass / n_def, 1) if n_def else None
    # presión sobre el poseedor
    tr = tracks[~tracks["estimated"].astype(bool) & tracks["role"].isin(["player", "goalkeeper"])][["frame", "label", "team_label", "x", "y"]]
    pp = possession.dropna(subset=["possessor"])
    pp = pp[pp["team"].isin(["A", "B"])]
    step = max(1, int(fps / 5))                            # 5 muestras por segundo bastan
    pp = pp[pp["frame"] % step == 0]
    car = pp.merge(tr, left_on=["frame", "possessor"], right_on=["frame", "label"], how="inner")
    byf = {f: g for f, g in tr[tr["frame"].isin(car["frame"])].groupby("frame")}
    dist = {"A": [], "B": []}
    for r in car.itertuples():
        g = byf.get(r.frame)
        if g is None:
            continue
        opp = g[g["team_label"] != r.team]
        opp = opp[opp["team_label"].isin(["A", "B"])]
        if not len(opp):
            continue
        dd = np.hypot(opp["x"].to_numpy(float) - r.x, opp["y"].to_numpy(float) - r.y).min()
        defending = "B" if r.team == "A" else "A"
        dist[defending].append(dd)
    for t in ("A", "B"):
        v = np.array(dist[t])
        out[t]["press_distance_m"] = round(float(np.median(v)), 1) if len(v) > 20 else None
        out[t]["press_share_pct"] = round(100 * float((v <= PRESS_M).mean()), 1) if len(v) > 20 else None
    for t in ("A", "B"):                                  # pases y pérdidas aún son ruidosos: no se enseñan
        out[t]["experimental"] = ["recoveries", "recoveries_by_zone", "ppda"]
    return out
