"""Anclas de calibración automáticas a partir del círculo central y la línea central (sin clics, sin modelo).

Cada --every-s segundos: analytics.ellipse_cal.calibrate_center sobre el fotograma (960x540) → H y posición de la
cámara. Se aceptan las soluciones que
  - encajan con las líneas del fotograma completo (calib_check.score_frame ≥ MIN_SCORE), y
  - ponen la cámara donde la ponen las demás buenas (una cámara de grada gira y hace zoom, pero no se mueve):
    a ≤ MAX_DC_M de la mediana.
Guarda output/<clip>/auto_anchors.json = {frame: H imagen→campo (resolución del vídeo)}, que usa
tools/anchor_calibrate.py como anclas. En paralelo (un proceso por núcleo).
Uso: .venv/bin/python tools/auto_anchors.py <clip> [--every-s 4]
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MIN_SCORE = 0.40


def _work(args):
    clip, frames, pitch_d = args
    from analytics.calib_check import score_frame
    from analytics import ellipse_cal, refine
    from analytics.ellipse_cal import calibrate_center
    from analytics.profile import from_profile
    pitch = from_profile(pitch_d)
    refine.use_pitch(pitch)                                     # color de líneas de este campo
    from analytics.profile import DEFAULT, across_transform
    across = pitch.layout == "across"
    # cruzado sobre un F11: la cámara se resuelve con el círculo y la línea central (blancos) del F11 y se gira
    ellipse_cal.use_pitch(DEFAULT if across else pitch)
    T = np.array(across_transform(pitch)) if across else np.eye(3)
    cap = cv2.VideoCapture(str(ROOT / "uploads" / f"{clip}.mp4"))
    out = []
    for f in frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f); ok, img = cap.read()
        if not ok:
            continue
        try:
            H, info = calibrate_center(cv2.resize(img, (960, 540)))
        except Exception:  # noqa: BLE001
            continue
        if H is None:
            continue
        S = np.diag([960 / img.shape[1], 540 / img.shape[0], 1.0])
        Hf = T @ H @ S; Hf /= Hf[2, 2]
        sc = score_frame(img, Hf, pitch)
        if sc is not None:
            C = np.array(info["C"], float)
            if across:                                          # posición de la cámara en coordenadas del partido
                c2 = T @ np.r_[C[:2], 1.0]; C = np.r_[c2[:2], C[2]]
            out.append(dict(frame=int(f), score=float(sc), C=[float(c) for c in C], H=Hf.reshape(-1).tolist()))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("clip"); ap.add_argument("--every-s", type=float, default=4.0)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    a = ap.parse_args()
    out = ROOT / "output" / a.clip
    meta = json.loads((out / "meta.json").read_text())
    from analytics.profile import from_meta
    pitch = from_meta(meta)
    step = max(1, int(a.every_s * meta["fps"]))
    frames = list(range(0, int(meta["frames"]), step))
    chunks = [(a.clip, frames[i::a.workers], pitch.to_dict()) for i in range(a.workers)]
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        res = [r for part in ex.map(_work, chunks) for r in part]
    (out / "auto_anchors_all.json").write_text(json.dumps([{k: r[k] for k in ("frame", "score", "C")} for r in res]))
    # El campo es simétrico por un giro de 180°: con solo líneas, la cámara de la banda "de abajo" y la de "arriba"
    # explican igual la imagen. Se canonizan todas al mismo lado (el de la mayoría) para que sean coherentes.
    L, W = pitch.length, pitch.width
    R180 = np.array([[-1, 0, L], [0, -1, W], [0, 0, 1.0]])
    good = [r for r in res if r["score"] >= MIN_SCORE]
    below = sum(r["C"][1] < W / 2 for r in good)
    flip_if_below = below < len(good) - below
    for r in good:
        if (r["C"][1] < W / 2) == flip_if_below:
            H = R180 @ np.array(r["H"]).reshape(3, 3); r["H"] = (H / H[2, 2]).reshape(-1).tolist()
            r["C"] = [L - r["C"][0], W - r["C"][1], r["C"][2]]
    if good:
        C0 = np.median([r["C"] for r in good], axis=0)
        # misma cámara: misma zona a lo largo del campo y misma altura; la distancia a la banda se estima peor
        good = [r for r in good if abs(r["C"][0] - C0[0]) <= 8 and abs(r["C"][2] - C0[2]) <= 2
                and (r["C"][1] - W / 2) * (C0[1] - W / 2) > 0 and abs(r["C"][1] - C0[1]) <= 25]
    anchors = {str(r["frame"]): r["H"] for r in good}
    (out / "auto_anchors.json").write_text(json.dumps(anchors))
    print(f"anclas automáticas: {len(anchors)} de {len(frames)} fotogramas probados ({len(res)} con solución) · "
          f"cámara en {np.round(C0, 1).tolist() if good else '-'} · {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
