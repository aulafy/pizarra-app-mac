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
