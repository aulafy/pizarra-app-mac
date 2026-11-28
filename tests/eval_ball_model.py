"""Evalúa un detector de balón aislado en SoccerTrack v1, sin modificar resultados de la app.

Ejemplo: .venv/bin/python tests/eval_ball_model.py --model external/ball_eval/football-ball-detection.pt
Solo ejecutar checkpoints de fuentes de confianza. La anotación del balón es una referencia de
centro en píxeles; no evalúa seguimiento temporal ni utilidad en otras cámaras.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analytics import pipeline as PL  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--clip', default='F_20200220_1_0000_0030')
    parser.add_argument('--every', type=int, default=96)
    parser.add_argument('--tile', type=int, default=640)
    parser.add_argument('--device', default='mps')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.every < 1 or args.tile < 2:
        parser.error('every debe ser positivo y tile al menos 2')
    base = ROOT / 'descargas/soccertrack/wide_view'
    ann = pd.read_csv(base / 'annotations' / f'{args.clip}.csv', header=[0, 1, 2], index_col=0)
    cap = cv2.VideoCapture(str(base / 'videos' / f'{args.clip}.mp4'))
    if not cap.isOpened():
        raise RuntimeError('No se pudo abrir el vídeo')
    detector = YOLO(str(args.model)).to(args.device)
    if len(detector.names) != 1 or 'ball' not in detector.names[0]:
        raise ValueError(f'Se esperaba un detector de una sola clase ball; recibido {detector.names}')
    settings = PL.Settings(imgsz=640, det_conf=.10, tiles='on')
    records, start = [], time.perf_counter()
    for frame in range(0, len(ann), args.every):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
        ok, image = cap.read()
        if not ok:
            raise RuntimeError(f'No se pudo leer el fotograma {frame}')
        row = ann.iloc[frame]
        ball = next(((team, pid) for team, pid in set((c[0], c[1]) for c in ann.columns)
                     if team == 'BALL' or pid == 'BALL'), None)
        if ball is None:
            raise RuntimeError('No hay anotación de balón')
        l, t, w, h = [row[(ball[0], ball[1], k)] for k in ('bb_left', 'bb_top', 'bb_width', 'bb_height')]
        gt = None if pd.isna(l) else (float(l + w / 2), float(t + h / 2))
        dets = PL.detect(detector, image, settings, {'imgsz': 640, 'device': args.device}, tile_size=args.tile)
        xy = (dets.xyxy[:, :2] + dets.xyxy[:, 2:]) / 2
        candidates = [[float(u), float(v), float(c)] for (u, v), c in zip(xy, dets.confidence)]
        records.append(dict(frame=frame, gt=gt, candidates=candidates))
        print(f'fotograma {frame}: {len(candidates)} candidatos', flush=True)
    cap.release()
    elapsed = time.perf_counter() - start
    for threshold in (.10, .25, .50):
        annotated = hits = chosen = correct = wrong = 0
        for r in records:
            if r['gt'] is None:
                continue
            annotated += 1
            candidates = [c for c in r['candidates'] if c[2] >= threshold]
            distances = [np.hypot(c[0] - r['gt'][0], c[1] - r['gt'][1]) for c in candidates]
            hits += bool(distances and min(distances) <= 15)
            if candidates:
                chosen += 1
                candidate = max(candidates, key=lambda c: c[2])
                good = np.hypot(candidate[0] - r['gt'][0], candidate[1] - r['gt'][1]) <= 15
                correct += good
                wrong += not good
        print(f'conf>={threshold:.2f}: candidato correcto {hits}/{annotated}, '
              f'selección correcta {correct}/{annotated}, incorrecta {wrong}/{chosen}', flush=True)
    print(f'tiempo total {elapsed:.1f}s · {len(records)} fotogramas')
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(dict(model=str(args.model), clip=args.clip, every=args.every,
                                               tile=args.tile, seconds=elapsed, records=records), indent=2))


if __name__ == '__main__':
    main()
