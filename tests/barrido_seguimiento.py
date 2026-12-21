"""Barrido de ajustes de ByteTrack en SoccerTrack v2, con las detecciones guardadas una sola vez.

1) detectar: detector como en el análisis (mosaico + fotograma entero), 1 de cada --paso fotogramas (2 = como
   analyze.py), todas las personas con confianza ≥ 0,1 (TRACK_LOW_CONF) -> <clip>_det.npz
2) barrer: para cada combinación de ajustes, ByteTrack a fps/paso y examen (cambios de identidad, pistas por jugador,
   peor jugador, cobertura) frente a las pistas anotadas. Es el seguidor crudo, antes de stitch.py.

Uso: python tests/barrido_seguimiento.py detectar 132877 [--fotogramas 3000]
     python tests/barrido_seguimiento.py barrer 132877 [--rejilla buffer=30,90,250 match=0.8,0.9]
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests"))
from eval_st2_deteccion import iou  # noqa: E402

D = ROOT / "datasets" / "soccertrack-v2" / "mot"


def detectar(clip: str, n: int, paso: int) -> None:
    import cv2
    from analytics.pipeline import BALL, TRACK_LOW_CONF, Settings, detect, load_models
    s = Settings(); det, _, kw, _, _ = load_models(s)
    cap = cv2.VideoCapture(str(D / "clips" / f"{clip}.mp4")); fps = cap.get(cv2.CAP_PROP_FPS) or 25
    filas = []
    for f in range(n):
        ok, im = cap.read()
        if not ok:
            break
        if f % paso:
            continue
        d = detect(det, im, s, kw); d = d[(d.class_id != BALL) & (d.confidence >= TRACK_LOW_CONF)]
        for b, c, k in zip(d.xyxy, d.confidence, d.class_id):
            filas.append([f, *b, c, k])
        if f % 500 == 0:
            print(clip, f, flush=True)
    np.savez_compressed(ROOT / "output" / f"{clip}_det.npz", d=np.array(filas, np.float32), fps=fps, paso=paso, n=f + 1)


def examen(g, frames, cajas, ids):
    from scipy.optimize import linear_sum_assignment
    from collections import Counter
    ultima, porj = {}, defaultdict(set); cambios = emp = tot = 0; dueno = defaultdict(Counter)
    for f, b, t in zip(frames, cajas, ids):
        gf = g.get(f)
        if gf is None:
            continue
        tot += len(gf)
        if not len(b):
            continue
        m = iou(gf[:, 1:], b); r, c = linear_sum_assignment(-m)
        for i, j in zip(r, c):
            if m[i, j] >= 0.5:
                p = int(gf[i, 0]); emp += 1; porj[p].add(int(t[j])); dueno[int(t[j])][p] += 1
                cambios += p in ultima and ultima[p] != t[j]; ultima[p] = t[j]
    n = max(len(porj), 1)
    return dict(cambios=int(cambios), pistas=round(sum(len(v) for v in porj.values()) / n, 2),
                peor=max((len(v) for v in porj.values()), default=0), cobertura=round(emp / max(tot, 1), 3),
                pureza=round(sum(max(v.values()) for v in dueno.values()) / max(emp, 1), 3))


def barrer(clip: str, rejilla: dict) -> list[dict]:
    import supervision as sv
    z = np.load(ROOT / "output" / f"{clip}_det.npz"); d = z["d"]; paso = int(z["paso"]); fps = float(z["fps"])
    a = np.loadtxt(D / f"{clip}.txt", delimiter=",", usecols=range(6))
    g = {int(f): np.c_[a[a[:, 0] == f][:, 1], a[a[:, 0] == f][:, 2], a[a[:, 0] == f][:, 3],
                       a[a[:, 0] == f][:, 2] + a[a[:, 0] == f][:, 4], a[a[:, 0] == f][:, 3] + a[a[:, 0] == f][:, 5]]
         for f in np.unique(a[:, 0]) if f <= d[:, 0].max()}
    por_f = defaultdict(list)
    for r in d:
        por_f[int(r[0])].append(r)
    marcos = sorted(range(0, int(d[:, 0].max()) + 1, paso))
    claves = list(rejilla); res = []
    for vals in itertools.product(*[rejilla[k] for k in claves]):
        p = dict(zip(claves, vals))
        tr = sv.ByteTrack(frame_rate=max(1, round(fps / paso)), lost_track_buffer=int(p.get("buffer", 30)),
                          minimum_matching_threshold=float(p.get("match", 0.9)),
                          track_activation_threshold=float(p.get("activ", 0.25)),
                          minimum_consecutive_frames=int(p.get("consec", 3)))
        F, B, T = [], [], []
        for f in marcos:
            rows = np.array(por_f.get(f, np.zeros((0, 7))), np.float32).reshape(-1, 7)
            xy = rows[:, 1:5].copy(); e = float(p.get("expand", 0))
            if e:                                    # IoU con margen (C-BIoU): cajas agrandadas solo para emparejar
                c = (xy[:, :2] + xy[:, 2:]) / 2; wh = (xy[:, 2:] - xy[:, :2]) * (1 + 2 * e) / 2; xy = np.c_[c - wh, c + wh]
            det = sv.Detections(xyxy=xy, confidence=rows[:, 5], class_id=rows[:, 6].astype(int))
            out = tr.update_with_detections(det); ob = out.xyxy.copy()
            if e and len(ob):
                c = (ob[:, :2] + ob[:, 2:]) / 2; wh = (ob[:, 2:] - ob[:, :2]) / (1 + 2 * e) / 2; ob = np.c_[c - wh, c + wh]
            F.append(f); B.append(ob); T.append(out.tracker_id if out.tracker_id is not None else np.zeros(0))
        r = dict(**p, **examen(g, F, B, T)); res.append(r); print(json.dumps(r), flush=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("modo", choices=["detectar", "barrer"]); ap.add_argument("clip")
    ap.add_argument("--fotogramas", type=int, default=3000); ap.add_argument("--paso", type=int, default=2)
    ap.add_argument("--rejilla", nargs="*", default=["buffer=30,90,250", "match=0.8,0.9", "activ=0.25,0.4"])
    a = ap.parse_args()
    if a.modo == "detectar":
        detectar(a.clip, a.fotogramas, a.paso)
    else:
        rej = {k: v.split(",") for k, v in (x.split("=") for x in a.rejilla)}
        res = barrer(a.clip, rej)
        (ROOT / "output" / f"{a.clip}_barrido.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
