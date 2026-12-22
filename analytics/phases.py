"""Fases de juego deterministas a partir de posesión, balón y posiciones en metros.

Cada fase es un tramo del partido con equipo, tipo, inicio, fin, resultado y valores medidos. No hay modelos de
lenguaje: son reglas ajustables (TH) para que todos los partidos se midan igual.

Tipos
- transicion_ofensiva: el equipo RECUPERA el balón fuera del último tercio rival y en los TH['trans_window_s']
  siguientes llega al último tercio o avanza al menos TH['trans_advance_m'] hacia la portería rival. Para el rival
  es un "ataque recibido en transición" (transición defensiva).
- ataque_estatico: el equipo tiene el balón en campo rival, la posesión dura ya al menos TH['static_min_age_s'] y
  el rival está organizado: al menos el TH['static_behind_share'] de sus jugadores de campo visibles (y al menos
  TH['static_min_visible'] visibles) por detrás del balón. Se usa una proporción porque una cámara táctica o de
  retransmisión no siempre enseña a todo el equipo. Tramos de TH['static_min_s'] o más.
- llegada_area: el balón entra en el área rival con el equipo en posesión (una por ataque: si el balón sale
  del área y vuelve sin que el rival lo tenga ni salga del último tercio, es la misma llegada).

Convención: "avance" = distancia recorrida hacia la portería rival, de 0 (propia línea de gol) a 105 (rival).
Solo se usan posiciones medidas (no estimadas) y fotogramas con calibración.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .tactics import _directions

L, W = 105.0, 68.0
BOX_X, BOX_HALF_W = 105.0 - 16.5, 20.16

TH = dict(
    gap_fill_s=1.0,          # huecos de posesión más cortos se consideran la misma posesión
    min_possession_s=0.5,
    recovery_gap_s=3.0,      # la posesión anterior del rival terminó hace menos de esto = recuperación
    trans_window_s=10.0,
    trans_advance_m=30.0,
    final_third=70.0,
    static_min_age_s=8.0,
    static_behind_share=0.75,  # proporción de rivales de campo VISIBLES por detrás del balón (sirve con cámara parcial)
    static_min_visible=5,
    static_min_s=3.0,
    same_attack_s=8.0,       # el balón sale del área y vuelve antes de esto, sin rival de por medio = la misma llegada
)

TH_F11 = dict(TH)


def use_pitch(pitch) -> dict:
    """Adapta geometría y umbrales al campo del partido. Fútbol 11 de 105 x 68: sin cambios."""
    global L, W, BOX_X, BOX_HALF_W, TH
    from .profile import DEFAULT
    pitch = pitch or DEFAULT
    L, W = pitch.length, pitch.width
    BOX_X, BOX_HALF_W = pitch.length - pitch.box_depth, pitch.box_half_w
    th = dict(TH_F11)
    th["final_third"] = round(L * TH_F11["final_third"] / 105.0, 1)            # 70 de 105 → dos tercios
    th["trans_advance_m"] = round(TH_F11["trans_advance_m"] * pitch.scale(), 1)
    th["static_min_visible"] = pitch.min_visible(0.5)                             # 11 → 5
    TH = th
    return th


LABELS = {
    "transicion_ofensiva": "Transición ofensiva",
    "ataque_estatico": "Ataque estático",
    "llegada_area": "Llegada al área",
}
OUTCOMES = {"area": "llegó al área", "ultimo_tercio": "llegó al último tercio", "perdida": "perdió el balón",
            "sin_llegada": "no llegó"}


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Tramos [inicio, fin] (incluidos) donde mask es True."""
    m = np.r_[False, mask, False].astype(int)
    d = np.diff(m)
    return list(zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0] - 1))


def possession_sequences(possession: pd.DataFrame, n: int, fps: float) -> list[dict]:
    team = np.full(n, None, dtype=object)
    pos = possession.dropna(subset=["team"])
    team[pos["frame"].to_numpy()] = pos["team"].to_numpy()
    # rellenar huecos cortos entre la misma posesión
    gap = int(TH["gap_fill_s"] * fps)
    last, last_f = None, -10**9
    for f in range(n):
        if team[f] is not None:
            if team[f] == last and 0 < f - last_f <= gap:
                team[last_f + 1:f] = last
            last, last_f = team[f], f
    seqs = []
    for k in ("A", "B"):
        for s, e in _runs(np.array([t == k for t in team])):
            if (e - s + 1) >= TH["min_possession_s"] * fps:
                seqs.append(dict(team=k, start=int(s), end=int(e)))
    seqs.sort(key=lambda x: x["start"])
    for i, q in enumerate(seqs):
        prev = seqs[i - 1] if i else None
        q["recovery"] = bool(prev and prev["team"] != q["team"] and (q["start"] - prev["end"]) <= TH["recovery_gap_s"] * fps)
        nxt = seqs[i + 1] if i + 1 < len(seqs) else None
        q["lost"] = bool(nxt and nxt["team"] != q["team"] and (nxt["start"] - q["end"]) <= TH["recovery_gap_s"] * fps)
    return seqs


def _mismo_ataque(seqs: list[dict], fin: int, f_box: int, rival: str, avance: np.ndarray, fps: float) -> bool:
    """¿La entrada en el área de f_box sigue el ataque que tenía el balón hasta `fin`? Un centro, un rebote o un segundo de
    balón sin dueño cortan la posesión, pero no son otra llegada. Sí lo son si el rival lo tuvo o el balón salió del último tercio."""
    if f_box - fin > TH["same_attack_s"] * fps:
        return False
    if any(q["team"] == rival and q["end"] > fin and q["start"] < f_box for q in seqs):
        return False
    return not (avance[~np.isnan(avance)] < TH["final_third"]).any()


def detect(tracks: pd.DataFrame, ball: pd.DataFrame, possession: pd.DataFrame, fps: float, n: int, pitch=None) -> dict:
    use_pitch(pitch)
    tracks = tracks[~tracks.get("estimated", pd.Series(False, index=tracks.index)).astype(bool)]
    dirs = _directions(tracks, n, fps)                     # +1: el equipo defiende x=0 (ataca hacia x=105)
    bx = np.full(n, np.nan); by = np.full(n, np.nan)
    b = ball.dropna(subset=["x", "y"])
    b = b[(b["x"] > -5) & (b["x"] < L + 5) & (b["y"] > -5) & (b["y"] < W + 5)]
    bx[b["frame"].to_numpy()] = b["x"].to_numpy(); by[b["frame"].to_numpy()] = b["y"].to_numpy()

    def adv(k, f, x):                                      # avance hacia la portería rival del equipo k
        return np.where(dirs[f, k] > 0, x, L - x)

    # jugadores de campo de cada equipo por detrás del balón, por fotograma (para el ataque estático)
    out = tracks[(tracks["role"] == "player") & tracks["team_label"].isin(["A", "B"])][["frame", "x", "team_label"]]
    out = out[out["frame"] < n]
    behind = {"A": np.zeros(n, int), "B": np.zeros(n, int)}   # behind[k][f]: jugadores de k entre balón y su portería
    visible = {"A": np.zeros(n, int), "B": np.zeros(n, int)}
    fr = out["frame"].to_numpy(); xs = out["x"].to_numpy(); tk = out["team_label"].to_numpy()
    for k_i, k in enumerate("AB"):
        m = tk == k
        f_k, x_k = fr[m], xs[m]
        visible[k] = np.bincount(f_k, minlength=n)[:n]
        ok = ~np.isnan(bx[f_k])
        f_k, x_k = f_k[ok], x_k[ok]
        # k defiende x=0 si dirs>0: está "por detrás del balón" si x_k < balón
        is_behind = np.where(dirs[f_k, k_i] > 0, x_k < bx[f_k], x_k > bx[f_k])
        behind[k] = np.bincount(f_k[is_behind], minlength=n)[:n]

    # "rival organizado" suavizado (1 s): el recuento de rivales por detrás del balón oscila fotograma a fotograma y
    # troceaba los tramos de ataque estático
    organised = {}
    ker = np.ones(max(1, int(fps))) / max(1, int(fps))
    for k in "AB":
        raw = ((visible[k] >= TH["static_min_visible"]) &
               (behind[k] >= TH["static_behind_share"] * np.maximum(visible[k], 1))).astype(float)
        organised[k] = np.convolve(raw, ker, mode="same") >= 0.5

    seqs = possession_sequences(possession, n, fps)
    phases = []
    ultima = {}                                            # última llegada de cada equipo: (fase, último fotograma del ataque)
    win = int(TH["trans_window_s"] * fps)
    for q in seqs:
        k_i = 0 if q["team"] == "A" else 1
        rival = "B" if q["team"] == "A" else "A"
        fs = np.arange(q["start"], q["end"] + 1)
        a = adv(k_i, fs, bx[fs]); yb = by[fs]
        valid = ~np.isnan(a)
        if valid.sum() < fps * 0.3:
            continue
        in_box = valid & (a >= BOX_X) & (np.abs(yb - W / 2) <= BOX_HALF_W)
        if in_box.any():
            f_box = int(fs[np.argmax(in_box)])
            maximo = round(float(np.nanmax(a)), 1)
            prev = ultima.get(q["team"])
            if prev and _mismo_ataque(seqs, prev[1], f_box, rival, adv(k_i, np.arange(prev[1], f_box), bx[prev[1]:f_box]), fps):
                prev[0]["value"] = max(prev[0]["value"], maximo)
            else:
                prev = [dict(type="llegada_area", team=q["team"], start=f_box, end=min(q["end"], f_box + int(2 * fps)),
                             outcome="area", value=maximo, extra={}), 0]
                phases.append(prev[0])
            ultima[q["team"]] = [prev[0], q["end"]]
        # transición ofensiva
        a0 = a[valid][0]
        if q["recovery"] and a0 < TH["final_third"]:
            w = valid & (fs <= q["start"] + win)
            aw = a[w]
            reached_third = bool((aw >= TH["final_third"]).any())
            advance = float(np.nanmax(aw) - a0) if len(aw) else 0.0
            if reached_third or advance >= TH["trans_advance_m"]:
                f_end = min(q["end"], q["start"] + win)
                box_w = in_box & (fs <= q["start"] + win)
                outcome = ("area" if box_w.any() else "ultimo_tercio" if reached_third
                           else "perdida" if q["lost"] and q["end"] <= q["start"] + win else "sin_llegada")
                phases.append(dict(type="transicion_ofensiva", team=q["team"], start=q["start"], end=int(f_end),
                                   outcome=outcome, value=round(advance, 1),
                                   extra=dict(inicio_m=round(float(a0), 1), recibe=rival)))
        # ataque estático
        age = (fs - q["start"]) / fps
        cond = valid & (a >= L / 2) & (age >= TH["static_min_age_s"]) & organised[rival][fs]
        # unir tramos separados por menos de 1 s (balón tapado un instante, recuento que oscila)
        runs, merged = _runs(cond), []
        for s_, e_ in runs:
            if merged and s_ - merged[-1][1] <= fps:
                merged[-1] = (merged[-1][0], e_)
            else:
                merged.append((s_, e_))
        for s, e in merged:
            if (e - s + 1) >= TH["static_min_s"] * fps:
                f0, f1 = int(fs[s]), int(fs[e])
                box_s = in_box[s:e + 1].any()
                outcome = "area" if box_s else ("perdida" if q["lost"] and f1 >= q["end"] - fps else "sin_llegada")
                phases.append(dict(type="ataque_estatico", team=q["team"], start=f0, end=f1, outcome=outcome,
                                   value=round((f1 - f0 + 1) / fps, 1),
                                   extra=dict(rivales_detras=int(np.median(behind[rival][fs[s:e + 1]])),
                                              rivales_visibles=int(np.median(visible[rival][fs[s:e + 1]])))))
    for i, p in enumerate(sorted(phases, key=lambda p: p["start"])):
        p["id"] = f"{p['type']}-{p['team']}-{p['start']}"
        p["t"] = round(p["start"] / fps, 2)
        p["dur"] = round((p["end"] - p["start"] + 1) / fps, 1)
    phases.sort(key=lambda p: p["start"])

    poss_s = {k: sum((q["end"] - q["start"] + 1) for q in seqs if q["team"] == k) / fps for k in "AB"}
    summary = {}
    for k in "AB":
        mine = [p for p in phases if p["team"] == k]
        st = [p for p in mine if p["type"] == "ataque_estatico"]
        tr = [p for p in mine if p["type"] == "transicion_ofensiva"]
        rv = [p for p in phases if p["type"] == "transicion_ofensiva" and p["team"] != k]
        static_s = sum(p["dur"] for p in st)
        summary[k] = dict(
            possession_s=round(poss_s[k], 1),
            static_attack_s=round(static_s, 1),
            static_attack_pct=round(100 * static_s / poss_s[k], 1) if poss_s[k] else None,
            static_attacks=len(st),
            static_to_box=sum(p["outcome"] == "area" for p in st),
            transitions=len(tr),
            transitions_to_box=sum(p["outcome"] == "area" for p in tr),
            transitions_received=len(rv),
            transitions_received_to_box=sum(p["outcome"] == "area" for p in rv),
            box_entries=sum(p["type"] == "llegada_area" for p in mine),
        )
    return dict(thresholds=TH, phases=phases, summary=summary, labels=LABELS, outcomes=OUTCOMES)
