"""Cámaras que recortan una imagen fija más amplia (Reeplayer, Veo y similares): de un fotograma a otro solo cambian
el zoom y la posición de la ventana de recorte. Entonces H_campo→imagen(t) = S(t) · H_base, con S una semejanza
(escala, giro mínimo y desplazamiento: 4 parámetros). Un fotograma con pocas líneas hereda la perspectiva del resto.

1. Orientación coherente (metrics.canonical_orientation) y fotogramas clave puntuados.
2. Base = mejor fotograma. Para cada fotograma bueno, S inicial = semejanza más próxima a H_t · H_base⁻¹.
3. Cada fotograma clave: ajuste de S a las líneas blancas (transformada de distancia), arrancando del bueno más
   cercano; se acepta si la puntuación llega a ACCEPT y no empeora.
4. Interpolación de S entre fotogramas clave (sin cruzar huecos de más de 3 s).
Copia previa: homographies_precrop.csv. Uso: .venv/bin/python tools/crop_refit.py <clip> [--no-recompute]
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
from analytics.metrics import canonical_orientation  # noqa: E402
from analytics.profile import from_meta  # noqa: E402

GOOD, ACCEPT = 0.50, 0.35

ap = argparse.ArgumentParser(); ap.add_argument("clip"); ap.add_argument("--key-s", type=float, default=0.5)
ap.add_argument("--no-recompute", action="store_true")
a = ap.parse_args()
out = ROOT / "output" / a.clip
meta = json.loads((out / "meta.json").read_text())
fps, pitch, IW, IH = meta["fps"], from_meta(meta), meta["width"], meta["height"]
refine.use_pitch(pitch)
pre = out / "homographies_precrop.csv"
if not pre.exists():
    shutil.copy(out / "homographies.csv", pre)
homs, nflip = canonical_orientation(pd.read_csv(pre), meta, pitch)
cols = [f"h{i}" for i in range(9)]
Hold = {int(r.frame): np.array([getattr(r, c) for c in cols], float).reshape(3, 3) for r in homs.itertuples()}
dets = pd.read_csv(out / "detections.csv", usecols=["frame", "x1", "y1", "x2", "y2"])
boxes_by = {f: g[["x1", "y1", "x2", "y2"]].to_numpy(float) for f, g in dets.groupby("frame")}
frames_all = sorted(Hold)
keys = frames_all[::max(1, int(a.key_s * fps))]
CX, CY = IW / 2, IH / 2


def S_of(p):
    """p = (log escala, giro, tx, ty) alrededor del centro de la imagen."""
    s, th, tx, ty = np.exp(p[0]), p[1], p[2], p[3]
    c, si = s * np.cos(th), s * np.sin(th)
    return np.array([[c, -si, CX - c * CX + si * CY + tx], [si, c, CY - si * CX - c * CY + ty], [0, 0, 1.0]])


def sim_fit(M):
    """Semejanza más próxima a M (imagen base → imagen t), ajustada sobre una rejilla de puntos de la imagen."""
    g = np.array([[x, y] for x in np.linspace(0, IW, 7) for y in np.linspace(IH * 0.2, IH, 5)])
    q = np.c_[g, np.ones(len(g))] @ M.T; q = q[:, :2] / q[:, 2:3]

    def r(p):
        z = np.c_[g, np.ones(len(g))] @ S_of(p).T
        return (z[:, :2] - q).ravel()
    sol = least_squares(r, np.zeros(4), x_scale=[0.05, 0.01, 50, 50])
    return sol.x, float(np.sqrt(np.mean(sol.fun ** 2)))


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
goodf = sorted(f for f in imgs if score[f] >= GOOD)
if len(goodf) < 3:
    sys.exit(f"pocos fotogramas buenos ({len(goodf)})")
base = max(goodf, key=lambda f: score[f])
Hb = np.linalg.inv(Hold[base])                       # campo → imagen base
P = {}
errs = []
for f in goodf:
    M = np.linalg.inv(Hold[f]) @ np.linalg.inv(Hb)      # imagen base → imagen t
    p, e = sim_fit(M / M[2, 2]); errs.append(e)
    if e < 25:                                          # si no es una semejanza, ese fotograma no sirve de semilla
        P[f] = p
print(f"{len(imgs)} fotogramas clave · buenos {len(goodf)} · base {base} ({score[base]:.2f}) · "
      f"error de semejanza mediano {np.median(errs):.1f} px · semillas {len(P)} · girados {nflip} · {time.time() - t0:.0f} s", flush=True)
MODEL = refine.MODEL
MB = np.c_[MODEL, np.ones(len(MODEL))] @ Hb.T          # modelo en la imagen base (homogéneo)


def fit(img, p0, boxes):
    lines, _ = refine.line_mask(img, boxes, relaxed=True)
    if lines.sum() < 150:
        return None
    dist = distance_transform_edt(1 - lines).astype(np.float32)

    def res(p):
        q = MB @ S_of(p).T
        w = q[:, 2]; uv = q[:, :2] / np.where(np.abs(w) < 1e-9, 1e-9, w)[:, None]
        vis = (w > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < IW - 1) & (uv[:, 1] >= 0.12 * IH) & (uv[:, 1] < IH - 1)
        r = np.zeros(len(MODEL))
        r[vis] = np.minimum(dist[uv[vis, 1].astype(int), uv[vis, 0].astype(int)], 25.0) / 25.0
        return np.r_[r * (len(MODEL) / max(vis.sum(), 1)) ** 0.5, (p - p0) * np.array([3.0, 30.0, 0.004, 0.004])]
    try:
        return least_squares(res, p0, loss="soft_l1", f_scale=0.3, x_scale=[0.02, 0.005, 20, 20], max_nfev=200).x
    except Exception:  # noqa: BLE001
        return None


pk = np.array(sorted(P))
best_p, fixed = dict(P), 0
for f in sorted(imgs):
    seeds = [P[f]] if f in P else []
    j = np.searchsorted(pk, f)
    for k in (j - 1, j):
        if 0 <= k < len(pk):
            seeds.append(best_p.get(int(pk[k]), P[int(pk[k])]))
    cand = None
    for s0 in seeds:
        p = fit(imgs[f], np.asarray(s0, float), boxes_by.get(f))
        if p is None:
            continue
        Hi = np.linalg.inv(S_of(p) @ Hb); Hi /= Hi[2, 2]
        sc = score_frame(imgs[f], Hi, pitch)
        if sc is not None and (cand is None or sc > cand[0]):
            cand = (sc, p)
    if cand and cand[0] >= ACCEPT and cand[0] >= score[f] - 0.02:
        if score[f] < ACCEPT:
            fixed += 1
        score[f], best_p[f] = cand[0], cand[1]
acc = sorted(f for f in best_p if score.get(f, -1) >= ACCEPT)
print(f"ajuste por recorte: recuperados {fixed} · aceptables {sum(v >= ACCEPT for v in score.values())}/{len(score)} · "
      f"{time.time() - t0:.0f} s", flush=True)

ak = np.array(acc)
rows = []
for f in frames_all:
    j = np.searchsorted(ak, f)
    lo, hi = (ak[j - 1] if j > 0 else None), (ak[j] if j < len(ak) else None)
    if lo is not None and hi is not None and hi - lo <= 3 * fps:
        w = (f - lo) / max(1, hi - lo); p = (1 - w) * best_p[lo] + w * best_p[hi]
    elif lo is not None and f - lo <= 0.5 * fps:
        p = best_p[lo]
    elif hi is not None and hi - f <= 0.5 * fps:
        p = best_p[hi]
    else:
        rows.append([f, 0, *(Hold[f] / Hold[f][2, 2]).reshape(-1)]); continue
    Hi = np.linalg.inv(S_of(p) @ Hb); Hi /= Hi[2, 2]
    rows.append([f, 0, *Hi.reshape(-1)])
pd.DataFrame(rows, columns=["frame", "segment", *cols]).to_csv(out / "homographies.csv", index=False)
if not a.no_recompute:
    video = ROOT / "uploads" / f"{a.clip}.mp4"
    subprocess.run([sys.executable, "analyze.py", str(video), "--reuse", "--no-auto-anchor"], cwd=ROOT, check=True,
                   stdout=subprocess.DEVNULL)
    m2 = json.loads((out / "meta.json").read_text())
    print("tras recalcular · filtro:", (m2.get("calibration_gate") or {}).get("valid_share"), "· control:",
          {k: v for k, v in (m2.get("calibration_check") or {}).items() if k in ("score", "label")}, flush=True)
