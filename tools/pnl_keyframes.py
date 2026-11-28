"""Calibra con PnLCalib fotogramas clave de un vídeo y guarda (fotograma, H imagen->campo, error de reproyección).

Uso: .venv/bin/python tools/pnl_keyframes.py <vídeo> <salida.npz> [--every 12] [--max-frames N]
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analytics.pnlcalib import PnLCalib  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("video"); p.add_argument("out")
p.add_argument("--every", type=int, default=12)
p.add_argument("--max-frames", type=int)
p.add_argument("--start", type=int, default=0)
a = p.parse_args()

cap = cv2.VideoCapture(a.video)
n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
if a.max_frames:
    n = min(n, a.start + a.max_frames)
W_, H_ = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
pc = PnLCalib(device="mps", width=W_, height=H_)       # resolución real (720p, 4K, vertical…), no siempre 1080p
frames, Hs, errs, pos = [], [], [], []
t0 = time.time()
f = a.start
cap.set(cv2.CAP_PROP_POS_FRAMES, f)
while f < n:
    ok, img = cap.read()
    if not ok:
        break
    if (f - a.start) % a.every == 0:
        r = pc.calibrate(img)
        if r is not None:
            frames.append(f); Hs.append(np.asarray(r["H"], float)); errs.append(float(r["raw"]["rep_err"])); pos.append(r["position"])
        k = (f - a.start) // a.every
        if k % 200 == 0:
            el = time.time() - t0
            print(f"calibración: {100 * (f - a.start) / max(1, n - a.start):.0f}% · fotograma {f} · {len(frames)} calibrados · {el:.0f} s", flush=True)
    f += 1
np.savez_compressed(a.out, frames=np.array(frames), H=np.array(Hs), err=np.array(errs), pos=np.array(pos))
print(f"hecho: {len(frames)} fotogramas clave en {time.time() - t0:.0f} s", flush=True)
