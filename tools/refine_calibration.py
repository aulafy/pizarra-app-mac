"""Corrige la calibración ajustándola a las líneas blancas del césped (para cámaras que se mueven o calibraciones
que se desvían). Cada KEY_S segundos: afina la homografía del fotograma (analytics/refine.refine_frame, ICP contra
los píxeles de línea, sin las cajas de los jugadores) y SOLO acepta el cambio si el control de calidad
(analytics/calib_check.score_frame) mejora. La corrección se reparte a los fotogramas intermedios (interpolada entre
fotogramas clave aceptados) y se recalcula el partido.
Copia de seguridad: homographies_prerefine.csv.
Uso: .venv/bin/python tools/refine_calibration.py <clip> [--key-s 0.5] [--no-recompute]
"""
import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analytics import refine  # noqa: E402
from analytics.calib_check import check, score_frame  # noqa: E402
from analytics.profile import from_meta  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("clip"); ap.add_argument("--key-s", type=float, default=0.5)
ap.add_argument("--no-recompute", action="store_true"); ap.add_argument("--min-gain", type=float, default=0.08)
ap.add_argument("--min-score", type=float, default=0.30, help="la calibración afinada debe llegar al menos a esto")
a = ap.parse_args()
out = ROOT / "output" / a.clip
meta = json.loads((out / "meta.json").read_text())
fps, pitch = meta["fps"], from_meta(meta)
refine.use_pitch(pitch)
pre = out / "homographies_prerefine.csv"
if not pre.exists():
    shutil.copy(out / "homographies.csv", pre)
homs = pd.read_csv(pre)
cols = [f"h{i}" for i in range(9)]
Hold = {int(r.frame): np.array([getattr(r, c) for c in cols], float).reshape(3, 3) for r in homs.itertuples()}
dets = pd.read_csv(out / "detections.csv", usecols=["frame", "x1", "y1", "x2", "y2"])
boxes_by = {f: g[["x1", "y1", "x2", "y2"]].to_numpy(float) for f, g in dets.groupby("frame")}
frames = sorted(Hold)
step = max(1, int(a.key_s * fps))
keys = frames[::step]
cap = cv2.VideoCapture(str(ROOT / "uploads" / f"{a.clip}.mp4"))
corr, t0, cur, img, s_old_l, s_new_l = {}, time.time(), -1, None, [], []
for i, f in enumerate(keys):
    while cur < f:
        ok = cap.grab(); cur += 1
        if not ok:
            break
    ok, img = cap.retrieve()
    if not ok:
        continue
    H0 = Hold[f]
    s0 = score_frame(img, H0, pitch)
    if s0 is None:
        continue
    near = [boxes_by.get(g) for g in range(f - 2, f + 3) if g in boxes_by]
    bx = np.vstack(near) if near else None
    try:
        H1, info = refine.refine_frame(img, H0, bx)
    except Exception:  # noqa: BLE001
        H1 = None
    if H1 is not None:
        s1 = score_frame(img, H1, pitch)
        if s1 is not None and s1 >= s0 + a.min_gain and s1 >= a.min_score:
            corr[f] = H1 @ np.linalg.inv(H0)             # corrección en el campo (campo → campo)
            s_old_l.append(s0); s_new_l.append(s1)
    if i % 200 == 0:
        print(f"{i}/{len(keys)} fotogramas clave · aceptados {len(corr)} · {time.time() - t0:.0f} s", flush=True)

# repartir la corrección: interpolada entre fotogramas clave aceptados cercanos (≤ 3 s) del mismo segmento
ck = np.array(sorted(corr))
seg_of = dict(zip(homs["frame"].astype(int), homs["segment"]))
new_rows = []
for r in homs.itertuples():
    f = int(r.frame); H0 = Hold[f]
    F = np.eye(3)
    if len(ck):
        j = np.searchsorted(ck, f)
        cand = [(ck[k], corr[ck[k]]) for k in (j - 1, j) if 0 <= k < len(ck) and abs(ck[k] - f) <= 3 * fps
                and seg_of.get(int(ck[k])) == r.segment]          # nunca se cruza de un segmento de cámara a otro
        if len(cand) == 2:
            (fa, Fa), (fb, Fb) = cand
            w = (f - fa) / max(1, fb - fa)
            F = (1 - w) * Fa / Fa[2, 2] + w * Fb / Fb[2, 2]
        elif len(cand) == 1:
            F = cand[0][1]
    Hn = F @ H0
    Hn = Hn / Hn[2, 2]
    new_rows.append([f, r.segment, *Hn.reshape(-1)])
pd.DataFrame(new_rows, columns=["frame", "segment", *cols]).to_csv(out / "homographies.csv", index=False)
gain = (np.median(s_new_l) - np.median(s_old_l)) if s_new_l else 0
print(f"fotogramas clave aceptados: {len(corr)}/{len(keys)} · mediana de líneas coincidentes en ellos "
      f"{np.median(s_old_l) if s_old_l else 0:.2f} → {np.median(s_new_l) if s_new_l else 0:.2f} (+{gain:.2f}) · {time.time() - t0:.0f} s")
if not a.no_recompute:
    video = ROOT / "uploads" / f"{a.clip}.mp4"
    subprocess.run([sys.executable, "analyze.py", str(video), "--reuse", "--no-auto-anchor"], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
    m2 = json.loads((out / "meta.json").read_text())
    print("control de calidad tras recalcular:", m2.get("calibration_check"))
    subprocess.run([sys.executable, "export_web.py", a.clip, "--video", str(video)], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
