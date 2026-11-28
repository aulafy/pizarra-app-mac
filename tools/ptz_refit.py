"""Cámara fija que gira y hace zoom: se resuelve su POSICIÓN una vez y en cada fotograma solo giro, inclinación,
alabeo y zoom (4 parámetros en vez de 8). Así un fotograma con pocas líneas hereda la geometría del resto.

1. Fotogramas clave cada --key-s con la calibración actual puntuada (calib_check.score_frame).
2. Los buenos (≥ GOOD) se descomponen en cámara (píxeles cuadrados, centro óptico en el centro): posición mediana C.
3. Cada fotograma clave se ajusta con C fija: se minimiza la distancia de las líneas del modelo proyectadas a las
   líneas blancas detectadas (transformada de distancia), arrancando del fotograma bueno más cercano. Se acepta solo
   si la puntuación llega a ACCEPT y no empeora.
4. Los 4 parámetros se interpolan entre fotogramas clave para todos los fotogramas (movimiento físico y suave).
Copia previa: homographies_preptz.csv. Uso: .venv/bin/python tools/ptz_refit.py <clip> [--no-recompute]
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
from scipy.ndimage import distance_transform_edt
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analytics import refine  # noqa: E402
from analytics.calib_check import score_frame  # noqa: E402
from analytics.profile import from_meta  # noqa: E402
from analytics.trajcal import camera_H  # noqa: E402

GOOD, ACCEPT = 0.45, 0.35

ap = argparse.ArgumentParser(); ap.add_argument("clip"); ap.add_argument("--key-s", type=float, default=0.5)
ap.add_argument("--no-recompute", action="store_true")
a = ap.parse_args()
out = ROOT / "output" / a.clip
meta = json.loads((out / "meta.json").read_text())
fps, pitch, IW, IH = meta["fps"], from_meta(meta), meta["width"], meta["height"]
refine.use_pitch(pitch)
pre = out / "homographies_preptz.csv"
if not pre.exists():
    shutil.copy(out / "homographies.csv", pre)
homs = pd.read_csv(pre)
cols = [f"h{i}" for i in range(9)]
Hold = {int(r.frame): np.array([getattr(r, c) for c in cols], float).reshape(3, 3) for r in homs.itertuples()}
dets = pd.read_csv(out / "detections.csv", usecols=["frame", "x1", "y1", "x2", "y2"])
boxes_by = {f: g[["x1", "y1", "x2", "y2"]].to_numpy(float) for f, g in dets.groupby("frame")}
frames_all = sorted(Hold)
keys = frames_all[::max(1, int(a.key_s * fps))]


def decompose(Hi2f):
    """H imagen→campo → (C, yaw, pitch, roll, log f) con píxeles cuadrados y centro óptico centrado, o None."""
    Hf = np.linalg.inv(Hi2f)
    c = np.array([IW / 2, IH / 2])
    A = Hf.copy(); A[0] -= c[0] * A[2]; A[1] -= c[1] * A[2]          # quita el centro óptico
    h1, h2 = A[:, 0], A[:, 1]
    # ejes perpendiculares y misma escala; cada condición se degenera en un caso (cámara de frente a la banda):
    # se combinan según lo bien condicionada que esté cada una
    da = h1[2] * h2[2]; db = h2[2] ** 2 - h1[2] ** 2
    cand = []
    if abs(da) > 1e-12 and -(h1[0] * h2[0] + h1[1] * h2[1]) / da > 0:
        cand.append((-(h1[0] * h2[0] + h1[1] * h2[1]) / da, abs(da)))
    if abs(db) > 1e-12 and (h1[0] ** 2 + h1[1] ** 2 - h2[0] ** 2 - h2[1] ** 2) / db > 0:
        cand.append(((h1[0] ** 2 + h1[1] ** 2 - h2[0] ** 2 - h2[1] ** 2) / db, abs(db)))
    if not cand:
        return None
    f2 = sum(v * w for v, w in cand) / sum(w for _, w in cand)
    f = np.sqrt(f2)
    Ki = np.diag([1 / f, 1 / f, 1.0])
    r1, r2, t = Ki @ h1, Ki @ h2, Ki @ A[:, 2]
    lam = 2.0 / (np.linalg.norm(r1) + np.linalg.norm(r2))
    r1, r2, t = r1 * lam, r2 * lam, t * lam
    if t[2] < 0:
        r1, r2, t = -r1, -r2, -t
    R = np.stack([r1, r2, np.cross(r1, r2)], axis=1)
    U, _, Vt = np.linalg.svd(R); R = U @ Vt
    C = -R.T @ t
    if C[2] < 0:
        return None
    fwd = R[2]                                                       # fila 3 = dirección de la mirada
    yaw = np.arctan2(fwd[0], fwd[1]); pit = np.arcsin(-np.clip(fwd[2], -1, 1))
    right0 = np.array([np.cos(yaw), -np.sin(yaw), 0.0]); down0 = np.cross(fwd, right0)
    roll = np.arctan2(R[0] @ down0, R[0] @ right0)
    return C, np.array([yaw, pit, roll, np.log(f)])


cap = cv2.VideoCapture(str(ROOT / "uploads" / f"{a.clip}.mp4"))
imgs, score, cur, t0 = {}, {}, -1, time.time()
for f in keys:
    while cur < f:
        if not cap.grab():
            break
        cur += 1
    ok, img = cap.retrieve()
    if not ok:
        continue
    imgs[f] = img
    s0 = score_frame(img, Hold[f], pitch)
    score[f] = -1.0 if s0 is None else s0
# Las coordenadas del campo pueden estar "en espejo" respecto a la cámara (y = 0 en la banda lejana): entonces la
# cámara sale bajo el césped. Se prueba con y → W − y y se usa la orientación que funcione en la mayoría.
MREF = np.array([[1, 0, 0], [0, -1, pitch.width], [0, 0, 1.0]])
dec = {m: {f: decompose(MREF @ Hold[f] if m else Hold[f]) for f in imgs if score[f] >= GOOD} for m in (False, True)}
MIR = sum(v is not None for v in dec[True].values()) > sum(v is not None for v in dec[False].values())
good = {f: v for f, v in dec[MIR].items() if v is not None}
MM = MREF if MIR else np.eye(3)
if len(good) < 3:
    sys.exit(f"pocos fotogramas buenos para fijar la cámara ({len(good)})")
Cs = np.array([v[0] for v in good.values()])
C0 = np.median(Cs, axis=0)
spread = np.median(np.linalg.norm(Cs - C0, axis=1))
print(f"{len(imgs)} fotogramas clave · buenos {len(good)} · cámara en {np.round(C0, 1).tolist()} "
      f"(dispersión mediana {spread:.1f} m) · {time.time() - t0:.0f} s", flush=True)
MODEL = (np.c_[refine.MODEL, np.ones(len(refine.MODEL))] @ MM.T)[:, :2]      # modelo en las coordenadas de la cámara


def fit_angles(img, ang0, boxes):
    lines, _ = refine.line_mask(img, boxes, relaxed=True)
    if lines.sum() < 200:
        return None
    dist = distance_transform_edt(1 - lines).astype(np.float32)

    def res(p):
        H = camera_H(np.r_[C0, p], IW, IH)
        q = np.c_[MODEL, np.ones(len(MODEL))] @ H.T
        w = q[:, 2]; uv = q[:, :2] / np.where(np.abs(w) < 1e-9, 1e-9, w)[:, None]
        vis = (w > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < IW - 1) & (uv[:, 1] >= 0.12 * IH) & (uv[:, 1] < IH - 1)
        r = np.full(len(MODEL), 0.0)
        ui, vi = uv[vis, 0].astype(int), uv[vis, 1].astype(int)
        r[vis] = np.minimum(dist[vi, ui], 25.0) / 25.0
        return np.r_[r, (p - ang0) * np.array([2.0, 2.0, 8.0, 1.0])]    # sin alejarse mucho del vecino; alabeo ~0
    try:
        sol = least_squares(res, ang0, loss="soft_l1", f_scale=0.3, x_scale=[0.01, 0.01, 0.005, 0.05], max_nfev=150)
    except Exception:  # noqa: BLE001
        return None
    return sol.x


gk = np.array(sorted(good))
ang = {f: good[f][1] for f in good}
best = {f: Hold[f] for f in imgs}
fixed = 0
for f in sorted(imgs):
    j = int(np.argmin(np.abs(gk - f)))
    seeds = [ang[gk[j]]]
    if f in good:
        seeds.insert(0, good[f][1])
    cand = None
    for s0 in seeds:
        p = fit_angles(imgs[f], s0, boxes_by.get(f))
        if p is None:
            continue
        Hf2i = camera_H(np.r_[C0, p], IW, IH)
        Hi = MM @ np.linalg.inv(Hf2i); Hi /= Hi[2, 2]
        sc = score_frame(imgs[f], Hi, pitch)
        if sc is not None and (cand is None or sc > cand[0]):
            cand = (sc, p, Hi)
    if cand and cand[0] >= ACCEPT and cand[0] >= score[f] - 0.02:
        if score[f] < ACCEPT:
            fixed += 1
        score[f], ang[f], best[f] = cand[0], cand[1], cand[2]
print(f"ajuste con la cámara fija: recuperados {fixed} · aceptables "
      f"{sum(v >= ACCEPT for v in score.values())}/{len(score)} · {time.time() - t0:.0f} s", flush=True)

# interpolar los 4 parámetros entre fotogramas clave aceptados (sin cruzar huecos de más de 3 s)
ak = np.array(sorted(f for f in ang if score.get(f, -1) >= ACCEPT))
rows = []
for f in frames_all:
    j = np.searchsorted(ak, f)
    lo, hi = (ak[j - 1] if j > 0 else None), (ak[j] if j < len(ak) else None)
    if lo is not None and hi is not None and hi - lo <= 3 * fps:
        w = (f - lo) / max(1, hi - lo); p = (1 - w) * ang[lo] + w * ang[hi]
    elif lo is not None and f - lo <= 0.5 * fps:
        p = ang[lo]
    elif hi is not None and hi - f <= 0.5 * fps:
        p = ang[hi]
    else:
        rows.append([f, 0, *(Hold[f] / Hold[f][2, 2]).reshape(-1)]); continue
    Hi = MM @ np.linalg.inv(camera_H(np.r_[C0, p], IW, IH)); Hi /= Hi[2, 2]
    rows.append([f, 0, *Hi.reshape(-1)])
pd.DataFrame(rows, columns=["frame", "segment", *cols]).to_csv(out / "homographies.csv", index=False)
meta["ptz_camera"] = dict(C=[float(v) for v in C0], spread_m=float(spread), good=len(good), mirrored=bool(MIR))
(out / "meta.json").write_text(json.dumps(meta, indent=2, default=float))
if not a.no_recompute:
    video = ROOT / "uploads" / f"{a.clip}.mp4"
    subprocess.run([sys.executable, "analyze.py", str(video), "--reuse", "--no-auto-anchor"], cwd=ROOT, check=True,
                   stdout=subprocess.DEVNULL)
    m2 = json.loads((out / "meta.json").read_text())
    print("tras recalcular · filtro:", m2.get("calibration_gate"), "· control:",
          {k: v for k, v in (m2.get("calibration_check") or {}).items() if k in ("score", "label")})
    subprocess.run([sys.executable, "export_web.py", a.clip, "--video", str(video)], cwd=ROOT, check=True,
                   stdout=subprocess.DEVNULL)
