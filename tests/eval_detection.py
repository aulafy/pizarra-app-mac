"""Detección de jugadores y balón frente a anotaciones manuales (SoccerTrack v1, partido amateur, vídeo panorámico
6500x1000 con 22 jugadores y balón anotados en cada fotograma).

Mide, en 1 de cada --every fotogramas:
  - jugadores: recall (anotados que detectamos, IoU ≥ 0,3 o centro dentro) y precisión (detecciones que son jugadores);
  - balón: recall a ≤ 15 px del anotado y falsos balones por fotograma.
Modos: "full", "tiles" histórico y "pipeline" (detección real con mosaico y NMS de producción).
Uso: .venv/bin/python tests/eval_detection.py [--every 10] [--modes full,tiles]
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
from analytics import pipeline as PL  # noqa: E402

D = ROOT / "descargas" / "soccertrack" / "wide_view"
ap = argparse.ArgumentParser(); ap.add_argument("--every", type=int, default=10)
ap.add_argument("--modes", default="full,tiles"); ap.add_argument("--clip", default="F_20200220_1_0000_0030")
ap.add_argument("--tile", type=int, default=1280); ap.add_argument("--conf", type=float, default=0.1)
ap.add_argument("--pipeline-tile", type=int, help="tesela experimental para el pipeline; por defecto, tamaño automático")
ap.add_argument("--output", type=Path, help="guardar candidatos por fotograma en JSON (un solo modo)")
a = ap.parse_args()
if a.every < 1 or a.tile < 1 or (a.pipeline_tile is not None and a.pipeline_tile < 2) or not 0 <= a.conf <= 1:
    ap.error('every y tile deben ser positivos; conf debe estar entre 0 y 1')
if set(a.modes.split(',')) - {'full', 'tiles', 'pipeline'}:
    ap.error('modos válidos: full, tiles, pipeline')
if a.output and len(a.modes.split(',')) != 1:
    ap.error('--output requiere un solo modo')

ann = pd.read_csv(D / "annotations" / f"{a.clip}.csv", header=[0, 1, 2], index_col=0)
det, _, det_kw, _, backend = PL.load_models(PL.Settings())
print("detector:", backend, det_kw)


def gt(fi):
    row = ann.iloc[fi]
    players, ball = [], None
    for team, pid in sorted(set((c[0], c[1]) for c in ann.columns)):
        try:
            l, t, w, h = (row[(team, pid, k)] for k in ("bb_left", "bb_top", "bb_width", "bb_height"))
        except KeyError:
            continue
        if np.isnan(l):
            continue
        if pid == "BALL" or team == "BALL":
            ball = (l + w / 2, t + h / 2)
        else:
            players.append((l, t, l + w, t + h))
    return np.array(players, float).reshape(-1, 4), ball


def run(img, mode):
    """Devuelve (cajas de personas que no son árbitro, centros de balón)."""
    H, W = img.shape[:2]
    if mode == "pipeline":
        settings = PL.Settings(det_conf=a.conf, tiles='on' if a.pipeline_tile is not None else 'auto')
        d = PL.detect(det, img, settings, det_kw, tile_size=a.pipeline_tile)
        people = d.xyxy[np.isin(d.class_id, [PL.PLAYER, PL.GOALKEEPER]) & (d.confidence >= settings.person_conf)]
        ball = d[d.class_id == PL.BALL]
        return people, [((bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2, float(conf))
                        for bb, conf in zip(ball.xyxy, ball.confidence)]
    if mode == "full":
        views = [(0, 0, img)]
    else:                                                # mosaico con solape del 20 %
        step = int(a.tile * 0.8)
        views = [(x, 0, img[:, x:x + a.tile]) for x in range(0, max(1, W - a.tile) + step, step)]
    boxes, cls, conf = [], [], []
    for x0, y0, v in views:
        r = det(v, conf=a.conf, verbose=False, **det_kw)[0]
        if r.boxes is None or not len(r.boxes):
            continue
        b = r.boxes.xyxy.cpu().numpy(); b[:, [0, 2]] += x0; b[:, [1, 3]] += y0
        boxes.append(b); cls.append(r.boxes.cls.cpu().numpy().astype(int)); conf.append(r.boxes.conf.cpu().numpy())
    if not boxes:
        return np.zeros((0, 4)), []
    b, c, s = np.vstack(boxes), np.concatenate(cls), np.concatenate(conf)
    keep = cv2.dnn.NMSBoxes([[*bb[:2], *(bb[2:] - bb[:2])] for bb in b], s.tolist(), 0.1, 0.5)
    keep = np.array(keep).reshape(-1) if len(keep) else np.array([], int)
    b, c, s = b[keep], c[keep], s[keep]
    people = b[(np.isin(c, [PL.PLAYER, PL.GOALKEEPER])) & (s >= 0.3)]
    balls = [((bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2, float(sc)) for bb, cc, sc in zip(b, c, s) if cc == 0]
    return people, balls


def match(gtb, pdb):
    if not len(gtb) or not len(pdb):
        return 0
    used, hit = set(), 0
    for g in gtb:
        gc = ((g[0] + g[2]) / 2, (g[1] + g[3]) / 2)
        best, bi = 0.0, None
        for j, p in enumerate(pdb):
            if j in used:
                continue
            ix = max(0, min(g[2], p[2]) - max(g[0], p[0])); iy = max(0, min(g[3], p[3]) - max(g[1], p[1]))
            inter = ix * iy; uni = (g[2] - g[0]) * (g[3] - g[1]) + (p[2] - p[0]) * (p[3] - p[1]) - inter
            iou = inter / uni if uni > 0 else 0
            inside = p[0] <= gc[0] <= p[2] and p[1] <= gc[1] <= p[3]
            sc = max(iou, 0.31 if inside else 0)
            if sc > best:
                best, bi = sc, j
        if best >= 0.3:
            used.add(bi); hit += 1
    return hit


cap = cv2.VideoCapture(str(D / "videos" / f"{a.clip}.mp4"))
n = len(ann)
for mode in a.modes.split(","):
    tp = ngt = npd = bhit = bgt = bfp = selected_hit = selected_count = frames = 0
    records = []
    for fi in range(0, n, a.every):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi); ok, img = cap.read()
        if not ok:
            continue
        frames += 1
        g, ball = gt(fi)
        people, balls = run(img, mode)
        h = match(g, people)
        tp += h; ngt += len(g); npd += len(people)
        records.append(dict(frame=fi, gt=[float(x) for x in ball] if ball is not None else None,
                            candidates=[[float(x) for x in candidate] for candidate in balls]))
        selected = max(balls, key=lambda b: b[2]) if balls else None
        selected_count += selected is not None
        if ball is not None:
            bgt += 1
            d = [np.hypot(bx - ball[0], by - ball[1]) for bx, by, _ in balls]
            selected_hit += bool(selected and np.hypot(selected[0] - ball[0], selected[1] - ball[1]) <= 15)
            bhit += int(bool(d) and min(d) <= 15)
            bfp += sum(1 for x in d if x > 15)
        else:
            bfp += len(balls)
    print(f"[{mode}] jugadores: recall {tp / max(1, ngt):.2f} ({tp}/{ngt}) · precisión {tp / max(1, npd):.2f} "
          f"({tp}/{npd}) · balón candidato: recall {bhit / max(1, bgt):.2f} ({bhit}/{bgt}) · "
          f"seleccionado correcto {selected_hit}/{bgt}, seleccionados {selected_count}/{frames} · "
          f"falsos balones/fotograma {bfp / max(1, frames):.2f} · fotogramas leídos {frames}")
    if a.output:
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(json.dumps(dict(mode=mode, clip=a.clip, every=a.every, records=records), indent=2))
