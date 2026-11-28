"""¿Desde qué tamaño de jugador se localizan bien la cabeza (nariz, ojos, orejas) y los hombros (orientación)? Modelo de pose de
Ultralytics sobre los recortes de los jugadores ya detectados en nuestros partidos (detections.csv).
Uso: .venv/bin/python medico/tests/pose_por_tamano.py <id> [<id> …]
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
model = YOLO("yolo11m-pose.pt")
K = {"nariz": (0, 0), "ojos": (1, 2), "orejas": (3, 4), "hombros": (5, 6)}   # COCO: cabeza y hombros
BINS = [0, 60, 100, 150, 250, 400, 2000]
for mid in sys.argv[1:]:
    d = pd.read_csv(ROOT / "output" / mid / "detections.csv", usecols=["frame", "cls", "x1", "y1", "x2", "y2"])
    d = d[d["cls"] == 2].assign(h=lambda x: x.y2 - x.y1)
    rng = np.random.default_rng(0)
    rows = []
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        g = d[(d.h >= lo) & (d.h < hi)]
        if len(g):
            rows.append(g.sample(min(40, len(g)), random_state=1))
    s = pd.concat(rows).sort_values("frame")
    cap = cv2.VideoCapture(str(ROOT / "uploads" / f"{mid}.mp4"))
    res = []
    for r in s.itertuples():
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(r.frame)); ok, img = cap.read()
        if not ok:
            continue
        h, w = r.y2 - r.y1, r.x2 - r.x1
        c = img[max(0, int(r.y1 - .15 * h)):int(r.y2 + .1 * h), max(0, int(r.x1 - .3 * w)):int(r.x2 + .3 * w)]
        if c.size == 0:
            continue
        sc = max(1.0, 384 / c.shape[0]); c = cv2.resize(c, None, fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC)
        out = model(c, verbose=False, imgsz=384)[0]
        if out.keypoints is None or len(out.keypoints.conf) == 0:
            res.append((r.h, 0, 0, 0)); continue
        cf = out.keypoints.conf[0].cpu().numpy()
        res.append((r.h, *(float(min(cf[a], cf[b])) for a, b in K.values())))
    R = pd.DataFrame(res, columns=["h", *K])
    R["bin"] = pd.cut(R.h, BINS)
    t = R.groupby("bin", observed=True).agg(n=("h", "size"), **{k: (k, lambda x: round(100 * (x > 0.5).mean())) for k in K})
    print(f"== {mid}  (% con confianza > 0,5 (ambos lados))"); print(t.to_string())
