"""Retransmisión de TV: qué fotogramas son juego en directo en plano general.

En una retransmisión hay primeros planos, repeticiones y grafismos. Si se analizan como juego, las distancias y los
eventos se cuentan dos veces (repeticiones) o salen posiciones absurdas (primeros planos). Por fotograma:
  - plano general: suficientes personas detectadas y pequeñas (altura mediana de las cajas < WIDE_H de la imagen);
  - repetición: la imagen se parece mucho a otra vista hace entre REPLAY_MIN_S y REPLAY_MAX_S segundos (la
    repetición de la cámara principal enseña lo mismo otra vez), durante al menos REPLAY_RUN_S seguidos.
Devuelve el conjunto de fotogramas válidos y un resumen. Mejor un hueco que un dato contado dos veces.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

WIDE_H = 0.16          # altura mediana de las personas / alto de la imagen por debajo de la cual es plano general
MIN_PEOPLE = 6
STEP_S = 0.5
REPLAY_MIN_S, REPLAY_MAX_S, REPLAY_RUN_S = 4.0, 120.0, 2.0
REPLAY_SIM = 0.93      # correlación de miniaturas a partir de la cual es "lo mismo otra vez"


def thumbs(video: Path, fps: float, step: int, n: int):
    cap = cv2.VideoCapture(str(video))
    out, cur = {}, -1
    for f in range(0, n, step):
        while cur < f:
            if not cap.grab():
                return out
            cur += 1
        ok, img = cap.retrieve()
        if not ok:
            continue
        g = cv2.cvtColor(cv2.resize(img, (48, 27), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
        g = (g - g.mean()) / (g.std() + 1e-6)
        out[f] = g.ravel()
    return out


def analyse(video: Path, dets: pd.DataFrame, fps: float, n_frames: int, height: int) -> tuple[set, dict]:
    step = max(1, int(STEP_S * fps))
    people = dets[dets["cls"].isin([1, 2, 3])] if "cls" in dets else dets
    h = (people["y2"] - people["y1"]) / max(1, height)
    per = pd.DataFrame({"frame": people["frame"], "h": h}).groupby("frame")["h"].agg(["median", "size"])
    keys = list(range(0, n_frames, step))
    wide = {}
    for f in keys:
        # el detector puede no correr en todos los fotogramas: se mira el más cercano con detecciones
        r = per.loc[f] if f in per.index else None
        wide[f] = bool(r is not None and r["size"] >= MIN_PEOPLE and r["median"] < WIDE_H)
    th = thumbs(video, fps, step, n_frames)
    fr = np.array(sorted(th)); M = np.stack([th[f] for f in fr]) if len(fr) else np.zeros((0, 1))
    sim_prev = np.zeros(len(fr))
    lo, hi = int(REPLAY_MIN_S / STEP_S), int(REPLAY_MAX_S / STEP_S)
    for i in range(len(fr)):
        a, b = max(0, i - hi), i - lo
        if b <= a:
            continue
        sim_prev[i] = float((M[a:b] @ M[i]).max() / M.shape[1])
    rep = sim_prev >= REPLAY_SIM
    run = max(1, int(REPLAY_RUN_S / STEP_S))
    replay = np.zeros(len(fr), bool)
    i = 0
    while i < len(rep):                                  # solo tramos seguidos (un plano repetido suelto no basta)
        if rep[i]:
            j = i
            while j < len(rep) and rep[j]:
                j += 1
            if j - i >= run:
                replay[max(0, i - 1):j + 1] = True
            i = j
        else:
            i += 1
    rep_f = {int(f): bool(r) for f, r in zip(fr, replay)}
    good_k = {f for f in keys if wide.get(f) and not rep_f.get(f, False)}
    valid = set()
    karr = np.array(keys)
    for f in range(n_frames):
        j = min(np.searchsorted(karr, f, side="right") - 1, len(karr) - 1)
        if j >= 0 and int(karr[j]) in good_k:
            valid.add(f)
    info = dict(checked=len(keys), wide_share=round(sum(wide.values()) / max(1, len(keys)), 3),
                replay_share=round(float(replay.mean()) if len(replay) else 0.0, 3),
                valid_share=round(len(valid) / max(1, n_frames), 3))
    return valid, info
