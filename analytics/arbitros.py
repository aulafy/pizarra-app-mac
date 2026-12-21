"""Comprobación de árbitros por color de camiseta.

El detector llama «árbitro» a porteros de color chillón, a jugadores de un equipo y a gente de la banda (medido en
7ec8: ~10 de 24 tramos «árbitro» largos estaban mal). Todos los árbitros de un partido visten igual, así que:
1) color del árbitro = mediana (pesada por fotogramas) de los tramos que el detector da como árbitro casi siempre;
2) un tramo votado árbitro cuyo color está lejos del árbitro y cerca de un equipo -> jugador;
3) lejos de árbitro y de equipos -> portero si el detector lo vio a ratos como portero, si no se quita (público).
Colores: descriptor Lab de teamcolor.descriptor (brillo rebajado).
"""
from __future__ import annotations

import numpy as np

SURE_SHARE = 0.8      # tramo «seguro» de árbitro: ≥ 80 % de sus detecciones con clase árbitro…
SURE_FRAMES = 100     # … y bastantes detecciones
NEAR_REF = 15.0       # distancia (Lab, L rebajado) por debajo de la cual el color es el del árbitro
FAR_REF = 20.0        # solo se quita (público) si está claramente lejos del árbitro
NEAR_TEAM = 13.0      # … o el de un equipo
GK_SHARE = 0.1        # visto como portero en ≥ 10 % de sus detecciones


def _wmedian(A: np.ndarray, w: np.ndarray) -> np.ndarray:
    out = []
    for j in range(A.shape[1]):
        i = np.argsort(A[:, j]); c = np.cumsum(w[i])
        out.append(A[i, j][np.searchsorted(c, c[-1] / 2)])
    return np.array(out)


def check_referees(role_cls: dict, colors: dict, share: dict, gk_share: dict, frames: dict, team: dict,
                   referee: int, player: int, goalkeeper: int) -> tuple[dict, dict]:
    """role_cls/colors/share/gk_share/frames/team: por track. Devuelve ({track: nuevo rol o None = quitar}, informe)."""
    have = {t: np.asarray(c, float) for t, c in colors.items() if c is not None}
    sure = [t for t, r in role_cls.items() if r == referee and t in have
            and share.get(t, 0) >= SURE_SHARE and frames.get(t, 0) >= SURE_FRAMES]
    rep = dict(checked=0, to_player=0, to_goalkeeper=0, removed=0, sure_referee_tracks=len(sure))
    if len(sure) < 2:
        return {}, dict(rep, skipped="pocos tramos seguros de árbitro")
    w = np.array([frames[t] for t in sure], float)
    kit = _wmedian(np.stack([have[t] for t in sure]), w)   # mediana: la gente del banquillo «árbitro» no la mueve
    teams = {}
    for k in (0, 1):
        ts = [t for t, r in role_cls.items() if r == player and team.get(t) == k and t in have]
        if ts:
            teams[k] = np.average(np.stack([have[t] for t in ts]), axis=0, weights=[frames[t] for t in ts])
    if not teams:
        return {}, dict(rep, skipped="sin colores de equipo")
    rep["referee_lab"] = [round(float(v), 1) for v in kit]
    out = {}
    for t, r in role_cls.items():
        if r != referee or t not in have:
            continue
        rep["checked"] += 1
        d_ref = float(np.linalg.norm(have[t] - kit))
        if d_ref < NEAR_REF:
            continue
        d_team = min(float(np.linalg.norm(have[t] - v)) for v in teams.values())
        if d_team < NEAR_TEAM:
            out[t] = player; rep["to_player"] += 1
        elif gk_share.get(t, 0) >= GK_SHARE:
            out[t] = goalkeeper; rep["to_goalkeeper"] += 1
        elif d_ref > FAR_REF:
            out[t] = None; rep["removed"] += 1
    return out, rep
