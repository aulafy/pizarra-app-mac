"""Filtro de calibración por fotograma: donde las líneas proyectadas no caen sobre las reales, NO hay datos.

Mejor un hueco que un dato falso. Cada STEP_S segundos se puntúa la calibración (calib_check.score_frame); un
fotograma clave es:
  - válido si la puntuación ≥ OK_SCORE,
  - inválido si < BAD_SCORE,
  - "sin pruebas" (pocas líneas a la vista: centro del campo, plano cerrado) → se decide por sus vecinos válidos.
Los fotogramas intermedios son válidos solo si sus dos fotogramas clave vecinos lo son (o uno válido y otro sin
pruebas). Devuelve el conjunto de fotogramas válidos y un resumen.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .calib_check import score_frame, score_fixed_frame

STEP_S = 0.5
OK_SCORE = 0.30
BAD_SCORE = 0.20


def gate(video: Path, Hs: dict, pitch, fps: float, step_s: float = STEP_S, camera=None) -> tuple[set, dict]:
    frames = sorted(Hs)
    if not frames:
        return set(), dict(checked=0)
    step = max(1, int(step_s * fps))
    # Selección por tiempo, no por índice: Hs puede contener huecos o ser disperso.
    keys = []
    for f in frames:
        if not keys or f - keys[-1] >= step:
            keys.append(f)
    if keys[-1] != frames[-1]:
        keys.append(frames[-1])
    cap = cv2.VideoCapture(str(video))
    state, cur, ok_img = {}, -1, False
    for f in keys:
        while cur < f:
            ok_img = cap.grab(); cur += 1
            if not ok_img:
                break
        if not ok_img:
            break
        ok, img = cap.retrieve()
        if not ok:
            continue
        s = score_fixed_frame(img, camera, pitch) if camera is not None else score_frame(img, np.asarray(Hs[f], float), pitch)
        state[f] = "nada" if s is None else ("ok" if s >= OK_SCORE else "mala" if s < BAD_SCORE else "dudosa")
    cap.release()
    # "sin pruebas" y "dudosa": se heredan del vecino válido más cercano (si lo hay a ≤ 3 s)
    ks = sorted(state)
    lab = {}
    for i, f in enumerate(ks):
        st = state[f]
        if st in ("ok", "mala"):
            lab[f] = st == "ok"; continue
        prev = next((state[ks[j]] for j in range(i - 1, -1, -1) if state[ks[j]] in ("ok", "mala") and f - ks[j] <= 3 * fps), None)
        nxt = next((state[ks[j]] for j in range(i + 1, len(ks)) if state[ks[j]] in ("ok", "mala") and ks[j] - f <= 3 * fps), None)
        lab[f] = (prev == "ok" or nxt == "ok") and "mala" not in (prev, nxt)
    valid = set()
    karr = np.array(ks)
    for f in frames:
        j = np.searchsorted(karr, f)
        a = lab.get(int(karr[j - 1])) if j > 0 else None
        b = lab.get(int(karr[j])) if j < len(karr) else None
        if j < len(karr) and f == int(karr[j]):
            if b is True:
                valid.add(f)
        elif 0 < j < len(karr) and a is True and b is True and int(karr[j]) - int(karr[j - 1]) <= 2 * step:
            valid.add(f)
    counts = {k: sum(1 for v in state.values() if v == k) for k in ("ok", "dudosa", "mala", "nada")}
    return valid, dict(checked=len(state), **counts, valid_share=round(len(valid) / max(1, len(frames)), 3))


# --- Comprobación con los jugadores (issue #4) ------------------------------------------------------------------
# Las líneas pueden «encajar» con una calibración equivocada (campos de fútbol 8 pintados sobre uno de 11, muchas
# líneas, focos): la puntuación sale buena y el minimapa pone a todos en una esquina. Los jugadores lo delatan:
#   - repartidos por la imagen pero amontonados en el campo (calibración aplastada);
#   - la mayoría fuera del campo.
MIN_PEOPLE = 5
OFF_MARGIN_M = 3.0
MAX_OFF_SHARE = 0.5
PERSON_M = 1.75            # altura típica: la separación en la imagen, medida en alturas de jugador, da la esperada
COLLAPSE = 0.3             # en el campo menos de esta fracción de la separación esperada = aplastada
MIN_EXPECTED_M = 6.0       # solo se juzga si se esperan al menos estos metros (si no, el ruido manda)


def plausibility(dets, Hs: dict, pitch, fps: float, width: float, step_s: float = STEP_S) -> tuple[set, dict]:
    """dets con foot_x_px, foot_y_px, x, y ya proyectados con Hs. Devuelve (fotogramas inverosímiles, resumen)."""
    if dets is None or not len(dets) or not Hs:
        return set(), dict(checked=0)
    step = max(1, int(step_s * fps))
    d = dets.dropna(subset=["x", "y", "foot_x_px"])
    d = d[d["frame"].isin(Hs)]
    by_frame = dict(tuple(d.groupby("frame")))
    keys = [f for f in sorted(by_frame) if f % step == 0] or sorted(by_frame)[::step]
    bad_keys, judged, reasons, checked = [], [], {"aplastada": 0, "fuera": 0}, 0
    for f in keys:
        g = by_frame[f]
        if len(g) < MIN_PEOPLE:
            continue
        checked += 1; judged.append(f)
        x, y = g["x"].to_numpy(float), g["y"].to_numpy(float)
        off = (x < -OFF_MARGIN_M) | (x > pitch.length + OFF_MARGIN_M) | (y < -OFF_MARGIN_M) | (y > pitch.width + OFF_MARGIN_M)
        px = g["foot_x_px"].to_numpy(float)
        hpx = float(np.median(g["y2"] - g["y1"])) if {"y1", "y2"} <= set(g.columns) else np.nan
        # separación lateral en la imagen pasada a metros con la altura de los jugadores (aguanta el zoom); de lado
        # el escorzo solo la reduce, así que la esperada es un mínimo
        expected = (np.percentile(px, 90) - np.percentile(px, 10)) / hpx * PERSON_M if hpx > 0 else 0.0
        pitch_spread = float(np.hypot(np.percentile(x, 90) - np.percentile(x, 10), np.percentile(y, 90) - np.percentile(y, 10)))
        # público o banquillo cerca de la cámara pueden ser mayoría; con la calibración bien, aun así quedan
        # varios jugadores dentro
        if off.mean() > MAX_OFF_SHARE and (~off).sum() < MIN_PEOPLE - 1:
            bad_keys.append(f); reasons["fuera"] += 1
        elif expected >= MIN_EXPECTED_M and pitch_spread < COLLAPSE * expected:
            bad_keys.append(f); reasons["aplastada"] += 1
    bad = set()
    if bad_keys:
        # cada fotograma sigue al fotograma clave comprobado más cercano (si está a menos de un paso)
        ck = np.array(sorted(judged))
        frames = np.array(sorted(Hs))
        j = np.clip(np.searchsorted(ck, frames), 1, len(ck)) if len(ck) > 1 else np.zeros(len(frames), int)
        if len(ck) > 1:
            left, right = ck[j - 1], ck[np.minimum(j, len(ck) - 1)]
            near = np.where(np.abs(frames - left) <= np.abs(right - frames), left, right)
        else:
            near = np.full(len(frames), ck[0])
        badk = set(bad_keys)
        bad = {int(f) for f, k in zip(frames, near) if int(k) in badk and abs(int(f) - int(k)) <= step}
    return bad, dict(checked=checked, implausible=len(bad_keys), **reasons,
                     implausible_share=round(len(bad_keys) / max(1, checked), 3))
