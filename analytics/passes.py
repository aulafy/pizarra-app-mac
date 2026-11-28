"""Pases con geometría: de dónde a dónde va el balón en cada pase detectado (events.csv, tipo "pass").

Origen = posición del balón en el último toque del pasador (último fotograma antes de la recepción con el balón a menos
de TOUCH_M de él); destino = posición del balón en la recepción. Todo atacando hacia +x (dirección de ataque de cada equipo por tramos, roles.direction_by_frame).

Por equipo y por puesto (si hay puestos):
  - adelante / atrás / en horizontal (más de 30° respecto a la línea de banda);
  - progresivos: el pase acerca el balón a la portería rival al menos un 25 % de lo que le faltaba y al menos 10 m
    (convención habitual), sin contar los que salen del propio tercio defensivo y siguen en campo propio;
  - al último tercio y al área (empiezan fuera y acaban dentro);
  - largos (≥ 30 m) y longitud media.
Son pases COMPLETADOS (el balón llega a un compañero): los fallados aparecen como pérdidas.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FORWARD_DEG = 30.0
LONG_M = 30.0
TOUCH_M = 2.0


def geometry(events: pd.DataFrame, possession: pd.DataFrame, ball: pd.DataFrame, tracks: pd.DataFrame,
             fps: float, pitch) -> pd.DataFrame:
    """Una fila por pase con origen y destino (atacando a +x) y sus clases."""
    from .roles import direction_by_frame
    ev = events[events["type"] == "pass"].copy() if len(events) else events.copy()
    if not len(ev):
        return pd.DataFrame()
    dfn = {t: direction_by_frame(tracks, t, pitch, fps) for t in ("A", "B")}
    b = ball.set_index("frame")[["x", "y"]]
    bx = b["x"].to_dict(); by = b["y"].to_dict()
    tr = tracks[~tracks["estimated"].astype(bool)] if "estimated" in tracks else tracks
    pos = {lab: g.set_index("frame")[["x", "y"]] for lab, g in tr.groupby("label")}
    L, W = pitch.length, pitch.width
    rows = []
    for e in ev.itertuples():
        f1 = int(e.frame)
        # último toque del pasador: el último fotograma antes de la recepción con el balón a menos de TOUCH_M de él
        # (la posesión "confirmada" sigue siendo suya mientras el balón viaja, hasta que el receptor lo controla)
        p = pos.get(e.from_label)
        if p is None:
            continue
        w = p.loc[(p.index >= f1 - 6 * fps) & (p.index < f1)]
        f0 = None
        for f, (x_, y_) in zip(w.index[::-1], w.to_numpy()[::-1]):
            bx_, by_ = bx.get(int(f)), by.get(int(f))
            if bx_ is not None and np.isfinite(bx_) and np.hypot(bx_ - x_, by_ - y_) < TOUCH_M:
                f0 = int(f); break
        if f0 is None or f1 not in b.index:
            continue
        x0, y0 = b.loc[f0, ["x", "y"]].to_numpy(float)
        x1, y1 = b.loc[f1, ["x", "y"]].to_numpy(float)
        if not np.isfinite([x0, y0, x1, y1]).all():
            continue
        d = dfn[e.team](f0) if e.team in dfn else 1
        if d < 0:
            x0, y0, x1, y1 = L - x0, W - y0, L - x1, W - y1
        rows.append(dict(frame=f1, f0=f0, team=e.team, from_label=e.from_label, to_label=e.to_label,
                         from_role=getattr(e, "from_role", None), to_role=getattr(e, "to_role", None),
                         x0=x0, y0=y0, x1=x1, y1=y1))
    g = pd.DataFrame(rows)
    if not len(g):
        return g
    dx, dy = g["x1"] - g["x0"], g["y1"] - g["y0"]
    g["length"] = np.hypot(dx, dy)
    g = g[g["length"] / np.maximum((g["frame"] - g["f0"]) / fps, 1 / fps) <= 35.0].copy()   # vuelo imposible: balón mal medido
    dx, dy = g["x1"] - g["x0"], g["y1"] - g["y0"]
    ang = np.degrees(np.arctan2(np.abs(dy), dx))                  # 0 = recto hacia la portería rival
    g["dir"] = np.where(ang <= 90 - FORWARD_DEG, "adelante", np.where(ang >= 90 + FORWARD_DEG, "atras", "horizontal"))
    goal = np.array([L, W / 2])
    d0 = np.hypot(goal[0] - g["x0"], goal[1] - g["y0"]); d1 = np.hypot(goal[0] - g["x1"], goal[1] - g["y1"])
    own_third = (g["x0"] < L / 3) & (g["x1"] < L / 2)
    g["progressive"] = ((d0 - d1) >= np.maximum(10.0, 0.25 * d0)) & ~own_third
    third = 2 * L / 3
    g["into_final_third"] = (g["x0"] < third) & (g["x1"] >= third)
    in_box = lambda x, y: (x >= L - pitch.box_depth) & (np.abs(y - W / 2) <= pitch.box_width / 2)
    g["into_box"] = ~in_box(g["x0"], g["y0"]) & in_box(g["x1"], g["y1"])
    g["long"] = g["length"] >= LONG_M
    return g


def summarise(g: pd.DataFrame) -> dict:
    def block(s: pd.DataFrame) -> dict:
        n = len(s)
        return dict(passes=n,
                    forward_pct=round(100 * float((s["dir"] == "adelante").mean()), 1) if n else None,
                    back_pct=round(100 * float((s["dir"] == "atras").mean()), 1) if n else None,
                    progressive=int(s["progressive"].sum()), into_final_third=int(s["into_final_third"].sum()),
                    into_box=int(s["into_box"].sum()), long=int(s["long"].sum()),
                    mean_length_m=round(float(s["length"].mean()), 1) if n else None)
    out = {}
    if not len(g):
        return out
    for t in ("A", "B"):
        s = g[g["team"] == t]
        out[t] = block(s)
        if "from_role" in s and s["from_role"].notna().any():
            out[t]["by_role"] = {r: block(x) for r, x in s.dropna(subset=["from_role"]).groupby("from_role")}
    return out
