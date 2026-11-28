"""Tiros y goles a partir del balón en metros, la posesión y la colocación de los jugadores.

Tiro: el balón, detectado a 6-SHOT_MAX_DIST_M de la portería que ataca un equipo que lo tenía, reaparece en la línea de
gol (o detrás) en menos de MAX_FLIGHT_S, a una velocidad media de vuelo de SHOT_MIN_MS a 40 m/s.
  - a puerta / gol: llega a la línea entre los postes (± margen);
  - fuera: llega a la línea de fondo fuera de los postes.
Los tiros bloqueados o parados lejos de la línea no se detectan todavía.
Gol: un tiro que llega entre los postes y, en los SAQUE_MIN_S..SAQUE_MAX_S siguientes, hay un SAQUE DE CENTRO
reconocido por la colocación (cada equipo, en su mayoría, en su propio campo y cerca de la línea de medio campo).
Sin ese saque se queda en "a puerta". El balón no siempre se ve en el saque; la colocación de los jugadores sí.

Se descartan los balones parados detrás de la línea de gol (detecciones falsas en la red o un balón de repuesto).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .tactics import _directions

L, W = 105.0, 68.0
POST = 3.66                 # medio ancho de la portería
SHOT_MIN_MS = 10.0          # velocidad media mínima del vuelo (antes → después)
MAX_FLIGHT_S = 1.5
SHOT_MAX_DIST_M = 32.0
AIM_MAX_M = 9.0             # la trayectoria corta la línea de gol a menos de esto del centro de la portería
POST_MARGIN = 1.0
SAQUE_MIN_S, SAQUE_MAX_S = 25.0, 240.0
SAQUE_SIDE_SHARE = 0.8          # algún jugador mal etiquetado no debe romperlo
SAQUE_HOLD_S = 1.5
STATIC_SPOT_MIN = 40            # detecciones en una celda de 0,5 m junto a la portería = objeto fijo


_F11 = dict(SHOT_MAX_DIST_M=SHOT_MAX_DIST_M, AIM_MAX_M=AIM_MAX_M)
HALF, KO_NEAR_M, ATT_NEAR_M = 52.5, 22.0, 25.0


def use_pitch(pitch) -> None:
    """Adapta geometría y distancias al campo del partido. Fútbol 11 de 105 x 68: sin cambios."""
    global L, W, POST, SHOT_MAX_DIST_M, AIM_MAX_M, HALF, KO_NEAR_M, ATT_NEAR_M
    from .profile import DEFAULT
    pitch = pitch or DEFAULT
    k = pitch.scale()
    L, W, POST, HALF = pitch.length, pitch.width, pitch.post, pitch.half
    SHOT_MAX_DIST_M = max(12.0, _F11["SHOT_MAX_DIST_M"] * k)
    AIM_MAX_M = max(POST + 2.0, _F11["AIM_MAX_M"] * k)
    KO_NEAR_M, ATT_NEAR_M = 22.0 * k, 25.0 * k


def kickoffs(tracks: pd.DataFrame, fps: float, n: int) -> list[int]:
    """Fotogramas en que empieza una colocación de saque de centro."""
    t = tracks[~tracks["estimated"].astype(bool) & (tracks["role"] == "player") & tracks["team_label"].isin(["A", "B"])]
    rows = []
    for (f, k), g in t.groupby(["frame", "team_label"]):
        # repartidos a lo ancho (no un corrillo junto al banquillo en una pausa)
        if len(g) >= 4 and g["y"].std() >= 6 * W / 68 and 0.18 * W <= g["y"].median() <= 0.82 * W:
            rows.append((f, k, max((g["x"] < HALF).mean(), (g["x"] > HALF).mean()), g["x"].median()))
    if not rows:
        return []
    df = pd.DataFrame(rows, columns=["frame", "team", "side", "med"]).pivot(index="frame", columns="team")
    if not {"A", "B"} <= set(df.columns.get_level_values(1)):
        return []                                         # con datos escasos puede faltar un equipo entero
    df = df.dropna()
    ok = ((df["side"]["A"] >= SAQUE_SIDE_SHARE) & (df["side"]["B"] >= SAQUE_SIDE_SHARE)
          & (np.sign(df["med"]["A"] - HALF) != np.sign(df["med"]["B"] - HALF))
          & ((df["med"]["A"] - HALF).abs() < KO_NEAR_M) & ((df["med"]["B"] - HALF).abs() < KO_NEAR_M))
    frames = df.index[ok].to_numpy()
    out, start, last = [], None, None
    for f in frames:                                      # tramos con datos (puede haber huecos sin calibración)
        if start is None or f - last > fps:
            if start is not None and (last - start) >= SAQUE_HOLD_S * fps:
                out.append(int(start))
            start = f
        last = f
    if start is not None and (last - start) >= SAQUE_HOLD_S * fps:
        out.append(int(start))
    merged = []
    for f in out:                                         # un saque, una entrada
        if not merged or f - merged[-1] > 20 * fps:
            merged.append(f)
    return merged


def detect(tracks: pd.DataFrame, ball: pd.DataFrame, possession: pd.DataFrame, fps: float, n: int, pitch=None) -> dict:
    """Con detecciones REALES del balón (no interpoladas): un balón rápido sale borroso y el detector lo pierde
    durante el disparo, así que se busca el par "antes" (a 6-32 m de la portería) → "después" (en la línea de gol o
    detrás) separado como mucho MAX_FLIGHT_S."""
    use_pitch(pitch)
    tr = tracks[~tracks["estimated"].astype(bool)]
    dirs = _directions(tr, n, fps)
    b = ball[ball["detected"].astype(bool)].dropna(subset=["x", "y"]).sort_values("frame")
    fr, x, y = b["frame"].to_numpy(), b["x"].to_numpy(float), b["y"].to_numpy(float)
    # balones quietos ≥ 2 s en el mismo sitio (red, balón de repuesto): fuera
    keep = np.ones(len(fr), bool)
    i = 0
    while i < len(fr):
        j = i
        while j + 1 < len(fr) and np.hypot(x[j + 1] - x[i], y[j + 1] - y[i]) < 0.6 and fr[j + 1] - fr[j] <= fps:
            j += 1
        if fr[j] - fr[i] >= 2 * fps:
            keep[i:j + 1] = False
        i = j + 1
    fr, x, y = fr[keep], x[keep], y[keep]
    # puntos fijos junto a las porterías donde se acumulan detecciones en todo el partido (un objeto que el detector
    # confunde con el balón y que se ve a ratos): se descartan en un radio de 0,8 m
    near_goal = (np.minimum(np.abs(x), np.abs(x - L)) <= 3) & (np.abs(y - W / 2) <= POST + 11)
    if near_goal.any():
        cells = pd.Series(list(zip(np.round(x[near_goal] / 0.5), np.round(y[near_goal] / 0.5)))).value_counts()
        hot = [(cx * 0.5, cy * 0.5) for (cx, cy), c in cells.items() if c >= STATIC_SPOT_MIN]
        bad = np.zeros(len(fr), bool)
        for hx, hy in hot:
            bad |= np.hypot(x - hx, y - hy) < 0.8
        fr, x, y = fr[~bad], x[~bad], y[~bad]
    tr_pos = tr[tr["role"].isin(["player", "goalkeeper"]) & tr["team_label"].isin(["A", "B"])][["frame", "x", "y", "team_label"]]
    att_near: dict = {}
    kos = kickoffs(tracks, fps, n)

    shots, last_f = [], -10**9
    for i in range(1, len(fr)):
        for gx in (0.0, L):
            if abs(x[i] - gx) > 2.0 or abs(y[i] - W / 2) > AIM_MAX_M + 3:
                continue
            # punto "antes" lejos de la línea, como mucho MAX_FLIGHT_S atrás: el más reciente que dé un vuelo creíble
            # (entre medias puede haber detecciones falsas o borrosas del balón en pleno disparo)
            j, dist, v = i - 1, None, None
            while j >= 0 and fr[i] - fr[j] <= MAX_FLIGHT_S * fps:
                if abs(x[j] - gx) > 4.0:
                    d_ = float(np.hypot(gx - x[j], W / 2 - y[j]))
                    v_ = float(np.hypot(x[i] - x[j], y[i] - y[j])) / max((fr[i] - fr[j]) / fps, 1 / fps)
                    if 6.0 <= d_ <= SHOT_MAX_DIST_M and SHOT_MIN_MS <= v_ <= 40.0:
                        dist, v = d_, v_
                        break
                j -= 1
            if dist is None:
                continue
            # equipo: el que ataca esa portería y tuvo el balón en los 2 s anteriores
            f0 = int(fr[j])
            att = [k for k in "AB" if (dirs[min(f0, n - 1), 0 if k == "A" else 1] > 0) == (gx == L)]
            if not att:
                continue
            k = att[0]
            # el tiro es del equipo que ataca esa portería (la posesión cerca del área es ruidosa: el jugador más
            # cercano al balón suele ser un defensor). Basta con que haya un atacante a menos de 25 m de la portería.
            near = att_near.get((f0 // 5) * 5)
            if near is None:
                g_ = tr_pos[(tr_pos["frame"] >= f0 - 12) & (tr_pos["frame"] <= f0 + 12) & (tr_pos["team_label"] == k)]
                near = bool((np.hypot(g_["x"] - gx, g_["y"] - W / 2) < ATT_NEAR_M).any())
                att_near[(f0 // 5) * 5] = near
            if not near:
                continue
            if f0 - last_f < 4 * fps:
                continue
            on = abs(y[i] - W / 2) <= POST + POST_MARGIN
            goal = on and any(SAQUE_MIN_S * fps <= ko - fr[i] <= SAQUE_MAX_S * fps for ko in kos)
            shots.append(dict(team=k, frame=f0, t=round(f0 / fps, 2), end=int(fr[i]), outcome="gol" if goal else
                              ("a_puerta" if on else "fuera"), dist_m=round(dist, 1), speed_ms=round(v, 1),
                              x=round(float(x[j]), 1), y=round(float(y[j]), 1)))
            last_f = f0
    # un saque de centro "explica" un solo gol: el ÚLTIMO tiro entre los postes antes de él (el gol es la jugada que
    # acaba justo antes de la celebración y el saque; un tiro anterior parado por el portero no lo es)
    cand = [s_ for s_ in shots if s_["outcome"] == "gol"]
    for s_ in cand:
        s_["outcome"] = "a_puerta"
    for ko in kos:
        prev = [s_ for s_ in cand if SAQUE_MIN_S * fps <= ko - s_["end"] <= SAQUE_MAX_S * fps and "kickoff" not in s_]
        if prev:
            g = max(prev, key=lambda s_: s_["end"])
            g["outcome"] = "gol"; g["kickoff"] = int(ko)
    summary = {k: dict(shots=sum(s_["team"] == k for s_ in shots),
                       on_target=sum(s_["team"] == k and s_["outcome"] in ("a_puerta", "gol") for s_ in shots),
                       goals=sum(s_["team"] == k and s_["outcome"] == "gol" for s_ in shots)) for k in "AB"}
    return dict(shots=shots, kickoffs=[int(k_) for k_ in kos], summary=summary,
                thresholds=dict(min_speed_ms=SHOT_MIN_MS, max_dist_m=SHOT_MAX_DIST_M, max_flight_s=MAX_FLIGHT_S))


GOAL_BEFORE_BOARD_S = 180.0     # el marcador se actualiza tras la celebración y las repeticiones


def apply_board(res: dict, board: dict | None, fps: float) -> dict:
    """Con el marcador leído de la retransmisión, los goles salen de ahí (equipo y momento aproximado) y no de la
    combinación tiro + saque de centro, que con un tiro mal medido se equivoca de jugada o de equipo.
    Cada gol del marcador se asigna al último tiro a puerta de ese equipo en los GOAL_BEFORE_BOARD_S anteriores al cambio;
    si no se detectó ningún tiro, el gol se añade igualmente (sin datos del disparo). Los demás "gol" pasan a
    "a puerta"."""
    if not board or not board.get("available") or not board.get("goals"):
        if board and board.get("available") and board.get("score"):
            for s_ in res["shots"]:                       # marcador sin cambios: no hubo goles en el vídeo
                if s_["outcome"] == "gol":
                    s_["outcome"] = "a_puerta"; s_.pop("kickoff", None)
            res["goal_source"] = "marcador"
        return _resummarise(res)
    if any(g.get("team") is None for g in board["goals"]):
        return res                                        # no se sabe qué lado del marcador es cada equipo
    for s_ in res["shots"]:
        if s_["outcome"] == "gol":
            s_["outcome"] = "a_puerta"; s_.pop("kickoff", None)
    for g in board["goals"]:
        hi = g["shown_frame"]; lo = hi - GOAL_BEFORE_BOARD_S * fps
        on = [s_ for s_ in res["shots"] if s_["team"] == g["team"] and lo <= s_["end"] <= hi and s_["outcome"] == "a_puerta"]
        if on:
            s_ = max(on, key=lambda s: s["end"])
            s_["outcome"] = "gol"; s_["source"] = "marcador"; s_["score"] = g["score"]
        else:
            res["shots"].append(dict(team=g["team"], frame=int(hi), t=round(hi / fps, 2), end=int(hi), outcome="gol",
                                     source="marcador", approx=True, score=g["score"]))
    res["shots"].sort(key=lambda s: s["frame"])
    res["goal_source"] = "marcador"
    return _resummarise(res)


def _resummarise(res: dict) -> dict:
    shots = res["shots"]
    res["summary"] = {k: dict(shots=sum(s_["team"] == k and not s_.get("approx") for s_ in shots),
                              on_target=sum(s_["team"] == k and s_["outcome"] in ("a_puerta", "gol") and not s_.get("approx")
                                            for s_ in shots),
                              goals=sum(s_["team"] == k and s_["outcome"] == "gol" for s_ in shots)) for k in "AB"}
    return res
