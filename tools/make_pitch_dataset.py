"""Conjunto de entrenamiento para el modelo de puntos del campo con NUESTROS partidos amateur (autoetiquetado).

El modelo de puntos clave (roboflow sports) se entrenó con retransmisiones y falla con cámaras amateur. En cada clip
de fútbol 11 hay fotogramas cuya calibración casa de verdad con las líneas blancas (calib_check ≥ MIN_SCORE): ahí se
proyectan los 32 puntos de la plantilla y se guardan como etiquetas (formato pose de Ultralytics). La orientación se
unifica a la convención del propio modelo (metrics.canonical_orientation + signo de referencia), para que no haya
ejemplos contradictorios entre clips.
Uso: .venv/bin/python tools/make_pitch_dataset.py --clips A B C --val D [--out datasets/pitch_amateur]
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analytics.calib_check import score_frame  # noqa: E402
from analytics.metrics import canonical_orientation  # noqa: E402
from analytics.pipeline import vertices_for  # noqa: E402
from analytics.profile import from_meta  # noqa: E402

MIN_SCORE, STEP_S, OUT_W = 0.55, 0.5, 960
ap = argparse.ArgumentParser()
ap.add_argument("--clips", nargs="+", required=True); ap.add_argument("--val", nargs="*", default=[])
ap.add_argument("--out", default="datasets/pitch_amateur"); ap.add_argument("--ref-sign", type=float, default=None)
a = ap.parse_args()
OUT = ROOT / a.out
for split in ("train", "val"):
    (OUT / "images" / split).mkdir(parents=True, exist_ok=True); (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)
cols = [f"h{i}" for i in range(9)]


def side_sign(H, w, h):
    q = np.array([H @ [w / 2, h * 0.65, 1.0], H @ [w / 2, h * 0.92, 1.0]])
    q = q[:, :2] / q[:, 2:3]
    return np.sign(q[1, 1] - q[0, 1])


stats = {}
ref = a.ref_sign
for clip in a.clips + a.val:
    split = "val" if clip in a.val else "train"
    out = ROOT / "output" / clip
    meta = json.loads((out / "meta.json").read_text())
    pitch = from_meta(meta)
    if pitch.format != "f11":
        print(f"{clip}: no es fútbol 11, se omite (la plantilla del modelo es de F11)"); continue
    w, h = meta["width"], meta["height"]
    homs, _ = canonical_orientation(pd.read_csv(out / "homographies.csv"), meta, pitch)
    H_all = homs[cols].to_numpy(float).reshape(-1, 3, 3)
    sgn = np.sign(np.median([side_sign(H, w, h) for H in H_all[:: max(1, len(H_all) // 200)]]))
    if ref is None:
        ref = sgn
    R = np.array([[-1.0, 0, pitch.length], [0, -1.0, pitch.width], [0, 0, 1.0]]) if sgn != ref else np.eye(3)
    V = vertices_for(pitch).astype(float)
    Hd = {int(f): R @ H for f, H in zip(homs["frame"], H_all)}
    step = max(1, int(STEP_S * meta["fps"]))
    want = sorted(f for f in Hd if f % step == 0)
    cap = cv2.VideoCapture(str(ROOT / "uploads" / f"{clip}.mp4"))
    cur, n = -1, 0
    for f in want:
        while cur < f:
            if not cap.grab():
                break
            cur += 1
        ok, img = cap.retrieve()
        if not ok:
            continue
        H = Hd[f]
        s = score_frame(img, H, pitch)
        if s is None or s < MIN_SCORE:
            continue
        Hi = np.linalg.inv(H)
        q = np.c_[V, np.ones(len(V))] @ Hi.T
        uv = q[:, :2] / q[:, 2:3]
        # "delante de la cámara" = mismo signo de w que el centro de la imagen llevado al campo y vuelto a la imagen
        c = H @ np.array([w / 2, h / 2, 1.0]); w0 = (Hi @ (c / c[2]))[2]
        front = np.sign(q[:, 2]) == np.sign(w0)
        vis = front & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
        if vis.sum() < 5:
            continue
        x0, y0 = uv[vis].min(0); x1, y1 = uv[vis].max(0)
        pad = 0.05
        x0, x1 = max(0, x0 - pad * w), min(w, x1 + pad * w); y0, y1 = max(0, y0 - pad * h), min(h, y1 + pad * h)
        kp = []
        for (u, v), vv in zip(uv, vis):
            kp += [u / w, v / h, 2] if vv else [0, 0, 0]
        line = [0, (x0 + x1) / 2 / w, (y0 + y1) / 2 / h, (x1 - x0) / w, (y1 - y0) / h, *kp]
        name = f"{clip}_{f:06d}"
        cv2.imwrite(str(OUT / "images" / split / f"{name}.jpg"), cv2.resize(img, (OUT_W, int(OUT_W * h / w))),
                    [cv2.IMWRITE_JPEG_QUALITY, 90])
        (OUT / "labels" / split / f"{name}.txt").write_text(" ".join(f"{v:.6f}" if isinstance(v, float) else str(v) for v in line) + "\n")
        n += 1
    stats[clip] = dict(split=split, frames=n, sign=float(sgn), flipped=bool(sgn != ref))
    print(f"{clip}: {n} fotogramas ({split}) · orientación {'girada' if sgn != ref else 'igual'}", flush=True)
(OUT / "data.yaml").write_text(f"path: {OUT}\ntrain: images/train\nval: images/val\nkpt_shape: [32, 3]\nnames:\n  0: pitch\n")
(OUT / "stats.json").write_text(json.dumps(stats, indent=1))
print("listo:", OUT)
