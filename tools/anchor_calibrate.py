"""Propaga la calibración desde los fotogramas BIEN calibrados a los malos (sin deriva acumulada).

1. Cada KEY_S segundos se puntúa la calibración actual (calib_check.score_frame). Los fotogramas clave con
   puntuación ≥ ANCHOR_SCORE son anclas.
2. Para cada fotograma clave malo: se registra DIRECTAMENTE contra las anclas más cercanas en el tiempo,
   emparejando el fondo con SIFT (register.features/match, sin las cajas de los jugadores) → H_t = H_ancla · G;
   se afina contra las líneas blancas (refine.refine_frame) y se acepta el mejor candidato solo si la puntuación
   llega a ACCEPT y mejora la actual.
3. Los fotogramas recuperados pasan a ser anclas para la siguiente pasada (hasta PASSES).
4. Se reparte la corrección a los fotogramas intermedios (solo dentro del mismo segmento de cámara) y se recalcula.
Copia previa: homographies_preanchor.csv.
Uso: .venv/bin/python tools/anchor_calibrate.py <clip> [--key-s 0.5] [--no-recompute]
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
from analytics.calib_check import score_frame  # noqa: E402
from analytics.profile import from_meta  # noqa: E402
from analytics.register import features, match  # noqa: E402

ANCHOR_SCORE, ACCEPT, PASSES, MAX_DT_S, N_NEAR = 0.40, 0.35, 3, 90.0, 4

MAX_KEYS = 2000            # partido entero: no más fotogramas clave que esto (cada uno cuesta ~1 s)
ap = argparse.ArgumentParser(); ap.add_argument("clip"); ap.add_argument("--key-s", type=float, default=None,
                                                                         help="por defecto 0,5 s (más en vídeos largos)")
ap.add_argument("--no-recompute", action="store_true")
ap.add_argument("--manual", action="store_true", help="los fotogramas con puntos marcados a mano son anclas (afinadas a las líneas)")
a = ap.parse_args()
out = ROOT / "output" / a.clip
meta = json.loads((out / "meta.json").read_text())
fps, pitch = meta["fps"], from_meta(meta)
refine.use_pitch(pitch)
pre = out / "homographies_preanchor.csv"
if not pre.exists():
    shutil.copy(out / "homographies.csv", pre)
homs = pd.read_csv(pre)
cols = [f"h{i}" for i in range(9)]
Hold = {int(r.frame): np.array([getattr(r, c) for c in cols], float).reshape(3, 3) for r in homs.itertuples()}
seg_of = dict(zip(homs["frame"].astype(int), homs["segment"]))
dets = pd.read_csv(out / "detections.csv", usecols=["frame", "x1", "y1", "x2", "y2"])
boxes_by = {f: g[["x1", "y1", "x2", "y2"]].to_numpy(float) for f, g in dets.groupby("frame")}
if a.key_s is None:                                      # 0,5 s en un clip; en un partido entero, lo justo para MAX_KEYS
    a.key_s = max(0.5, len(Hold) * 2 / fps / MAX_KEYS) if len(Hold) else 0.5
keys = sorted(Hold)[::max(1, int(a.key_s * fps))]
manual_frames = set()
auto = {}
if (out / "auto_anchors.json").exists():                 # anclas automáticas (círculo central): tools/auto_anchors.py
    auto = {int(k): np.array(v, float).reshape(3, 3) for k, v in json.loads((out / "auto_anchors.json").read_text()).items()}
    keys = sorted(set(keys) | set(auto))
if a.manual:
    match_ = next(m for m in json.loads((ROOT / "web" / "data" / "matches.json").read_text()) if m["id"] == a.clip)
    manual_frames = {int(x["frame"]) for x in (match_.get("calibration") or {}).get("anchors", []) if int(x["frame"]) in Hold}
    keys = sorted(set(keys) | manual_frames)

# 1) leer los fotogramas clave una vez (reducidos para SIFT) y puntuar la calibración actual
SC = 960 / max(1, meta["width"])                          # SIFT en 960 px de ancho (rápido); H se reescala
S = np.diag([SC, SC, 1.0]); Si = np.linalg.inv(S)
cap = cv2.VideoCapture(str(ROOT / "uploads" / f"{a.clip}.mp4"))
imgs, feats, score, Hbest = {}, {}, {}, {}
cur, t0 = -1, time.time()
for f in keys:
    while cur < f:
        if not cap.grab():
            break
        cur += 1
    ok, img = cap.retrieve()
    if not ok:
        continue
    imgs[f] = img
    s0 = score_frame(img, Hold[f], pitch) if f in Hold else None
    score[f] = -1.0 if s0 is None else s0
    Hbest[f] = Hold.get(f)
    if f in auto:
        sa = score_frame(img, auto[f], pitch)
        if sa is not None and sa > score[f]:
            score[f], Hbest[f] = sa, auto[f]
for f in manual_frames & set(imgs):                   # anclas manuales: se afinan a las líneas y valen como ancla
    try:
        Hr, _ = refine.refine_frame(imgs[f], Hold[f], boxes_by.get(f))
    except Exception:  # noqa: BLE001
        Hr = None
    s_r = score_frame(imgs[f], Hr, pitch) if Hr is not None else None
    if s_r is not None and s_r > score[f]:
        score[f], Hbest[f] = s_r, Hr
    print(f"  ancla manual {f}: puntuación {score[f]:.2f}", flush=True)
    if score[f] >= 0.25:
        score[f] = max(score[f], ANCHOR_SCORE)
print(f"anclas automáticas usadas: {sum(1 for f in auto if f in score and score[f] >= ANCHOR_SCORE)} de {len(auto)}")
print(f"{len(imgs)} fotogramas clave leídos · anclas iniciales {sum(v >= ANCHOR_SCORE for v in score.values())} · "
      f"{time.time() - t0:.0f} s", flush=True)


def feat(f):
    if f not in feats:
        small = cv2.resize(imgs[f], None, fx=SC, fy=SC, interpolation=cv2.INTER_AREA)
        b = boxes_by.get(f)
        feats[f] = features(small, None if b is None else b * SC)
    return feats[f]


fixed = 0
for p in range(PASSES):
    anchors = np.array(sorted(f for f, v in score.items() if v >= ANCHOR_SCORE))
    if not len(anchors):
        print("sin anclas buenas: hace falta marcar puntos a mano en algún fotograma"); break
    todo = [f for f in imgs if score[f] < ACCEPT]
    newly = 0
    for f in todo:
        j = np.searchsorted(anchors, f)
        near = sorted(anchors[max(0, j - N_NEAR):j + N_NEAR], key=lambda x: abs(x - f))[:N_NEAR]
        near = [x for x in near if abs(x - f) <= MAX_DT_S * fps]
        best_s, best_H = score[f], None
        for an in near:
            G, inl = match(feat(f), feat(an))             # imagen t (reducida) -> imagen ancla (reducida)
            if G is None:
                continue
            Hc = Hbest[an] @ Si @ G @ S                    # imagen t (completa) -> campo
            Hc = Hc / Hc[2, 2]
            s1 = score_frame(imgs[f], Hc, pitch)
            try:
                Hr, _ = refine.refine_frame(imgs[f], Hc, boxes_by.get(f))
            except Exception:  # noqa: BLE001
                Hr = None
            if Hr is not None:
                s2 = score_frame(imgs[f], Hr, pitch)
                if s2 is not None and (s1 is None or s2 > s1):
                    Hc, s1 = Hr, s2
            if s1 is not None and s1 > best_s:
                best_s, best_H = s1, Hc
        if best_H is not None and best_s >= ACCEPT:
            score[f], Hbest[f] = best_s, best_H
            newly += 1
    fixed += newly
    print(f"pasada {p + 1}: recuperados {newly} de {len(todo)} · {time.time() - t0:.0f} s", flush=True)
    if not newly:
        break

# 4) repartir: corrección (campo → campo) interpolada entre fotogramas clave recuperados del mismo segmento
corr = {f: Hbest[f] @ np.linalg.inv(Hold[f]) for f in Hbest
        if f in Hold and Hbest[f] is not None and not np.allclose(Hbest[f], Hold[f])}
ck = np.array(sorted(corr))
rows = []
for r in homs.itertuples():
    f = int(r.frame); F = np.eye(3)
    if len(ck):
        j = np.searchsorted(ck, f)
        cand = [(ck[k], corr[ck[k]]) for k in (j - 1, j) if 0 <= k < len(ck) and abs(ck[k] - f) <= a.key_s * fps * 1.5
                and seg_of.get(int(ck[k])) == r.segment]
        if len(cand) == 2:
            (fa, Fa), (fb, Fb) = cand; w = (f - fa) / max(1, fb - fa)
            F = (1 - w) * Fa / Fa[2, 2] + w * Fb / Fb[2, 2]
        elif len(cand) == 1:
            F = cand[0][1]
    Hn = F @ Hold[f]; Hn /= Hn[2, 2]
    rows.append([f, r.segment, *Hn.reshape(-1)])
for f, Hb in Hbest.items():                              # fotogramas sin calibración previa recuperados
    if f not in Hold and Hb is not None and score.get(f, -1) >= ACCEPT:
        rows.append([f, seg_of.get(f, 0), *(Hb / Hb[2, 2]).reshape(-1)])
rows.sort(key=lambda r: r[0])
pd.DataFrame(rows, columns=["frame", "segment", *cols]).to_csv(out / "homographies.csv", index=False)
good = sum(v >= ACCEPT for v in score.values())
print(f"fotogramas clave con calibración aceptable: {good}/{len(score)} ({100 * good / max(1, len(score)):.0f} %) · "
      f"recuperados {fixed} · {time.time() - t0:.0f} s")
if not a.no_recompute:
    video = ROOT / "uploads" / f"{a.clip}.mp4"
    subprocess.run([sys.executable, "analyze.py", str(video), "--reuse", "--no-auto-anchor"], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
    m2 = json.loads((out / "meta.json").read_text())
    print("tras recalcular · filtro:", m2.get("calibration_gate"), "· control:",
          {k: v for k, v in (m2.get("calibration_check") or {}).items() if k in ("score", "label")})
    subprocess.run([sys.executable, "export_web.py", a.clip, "--video", str(video)], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
