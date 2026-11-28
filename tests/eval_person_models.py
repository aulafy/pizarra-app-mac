"""Compara detección de personas contra SoccerTrack v1 sin inferir equipos ni roles.

Ejemplo: .venv/bin/python tests/eval_person_models.py --model external/person_eval/yolo11s.pt
Requiere SoccerTrack v1 en descargas/soccertrack/wide_view. El detector COCO solo
produce «persona», así que un acierto no confirma jugador, equipo o identidad.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analytics import pipeline as PL  # noqa: E402


def boxes_from_row(ann, frame):
    row = ann.iloc[frame]
    boxes = []
    for team, player in sorted({(c[0], c[1]) for c in ann.columns}):
        if team == 'BALL' or player == 'BALL':
            continue
        try:
            x, y, w, h = [row[(team, player, k)] for k in ('bb_left', 'bb_top', 'bb_width', 'bb_height')]
        except KeyError:
            continue
        if np.isfinite([x, y, w, h]).all() and w > 0 and h > 0:
            boxes.append([x, y, x + w, y + h])
    return np.array(boxes, dtype=float).reshape(-1, 4)


def match(gt, pred):
    """Emparejamiento uno a uno: IoU >= .3 o centro anotado dentro de caja detectada."""
    if not len(gt) or not len(pred):
        return 0
    tl = np.maximum(gt[:, None, :2], pred[None, :, :2])
    br = np.minimum(gt[:, None, 2:], pred[None, :, 2:])
    inter = np.prod(np.maximum(br - tl, 0), axis=2)
    ag = np.prod(gt[:, 2:] - gt[:, :2], axis=1)
    ap = np.prod(pred[:, 2:] - pred[:, :2], axis=1)
    union = ag[:, None] + ap[None, :] - inter
    iou = inter / np.maximum(union, 1e-9)
    center = (gt[:, :2] + gt[:, 2:]) / 2
    inside = ((center[:, None, :] >= pred[None, :, :2]) & (center[:, None, :] <= pred[None, :, 2:])).all(axis=2)
    valid = (iou >= .3) | inside
    # Maximizamos primero el número de aciertos, después el solapamiento.
    rows, cols = linear_sum_assignment(-(valid.astype(float) * 2 + iou * valid))
    return int(valid[rows, cols].sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model', type=Path, required=True)
    ap.add_argument('--clip', default='F_20200220_1_0030_0060')
    ap.add_argument('--every', type=int, default=48)
    ap.add_argument('--output', type=Path)
    args = ap.parse_args()
    if args.every < 1:
        ap.error('every debe ser positivo')
    base = ROOT / 'descargas/soccertrack/wide_view'
    ann = pd.read_csv(base / 'annotations' / f'{args.clip}.csv', header=[0, 1, 2], index_col=0)
    cap = cv2.VideoCapture(str(base / 'videos' / f'{args.clip}.mp4'))
    if not cap.isOpened():
        raise RuntimeError('No se pudo abrir el vídeo')
    settings = PL.Settings()
    actual, _, kw, _, backend = PL.load_models(settings)
    other = YOLO(str(args.model)).to(settings.device)
    if other.names.get(0) != 'person':
        raise ValueError('El modelo alternativo no tiene person en clase 0')
    records = []
    for f in range(0, len(ann), args.every):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, image = cap.read()
        if not ok:
            raise RuntimeError(f'No se pudo leer el fotograma {f}')
        gt = boxes_from_row(ann, f)
        d = PL.detect(actual, image, settings, kw)
        e = PL.detect(other, image, settings, {'imgsz': settings.imgsz, 'device': settings.device})
        d = d[(d.class_id != PL.BALL) & (d.confidence >= settings.person_conf)]
        e = e[(e.class_id == 0) & (e.confidence >= settings.person_conf)]
        record = dict(frame=f, gt=len(gt), actual_count=len(d), actual_hit=match(gt, d.xyxy),
                      generic_count=len(e), generic_hit=match(gt, e.xyxy))
        records.append(record)
        print(f, record, flush=True)
    cap.release()
    for name in ('actual', 'generic'):
        hits = sum(r[name + '_hit'] for r in records)
        pred = sum(r[name + '_count'] for r in records)
        gt = sum(r['gt'] for r in records)
        print(f'{name}: {hits}/{gt} anotados, {hits}/{pred} detecciones coincidentes')
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(dict(clip=args.clip, every=args.every, backend=backend, records=records), indent=2))


if __name__ == '__main__':
    main()
