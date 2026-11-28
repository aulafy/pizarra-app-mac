"""Comparación visual de detectores de personas; no sustituye anotaciones manuales.

Recorta el mismo vídeo con pipeline.detect y guarda imágenes con cajas por modelo. El modelo
COCO no distingue jugadores, árbitros ni espectadores: no se integra en producción.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analytics import pipeline as PL  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('video', type=Path)
    ap.add_argument('--model', type=Path, required=True, help='Modelo genérico COCO de fuente confiable')
    ap.add_argument('--frames', nargs='+', type=int, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--sports-backend', choices=['auto', 'coreml', 'torch'], default='auto')
    args = ap.parse_args()
    settings = PL.Settings(backend=args.sports_backend)
    current, _, kwargs, _, backend = PL.load_models(settings)
    generic = YOLO(str(args.model)).to(settings.device)
    if generic.names.get(0) != 'person':
        raise ValueError('El modelo genérico no tiene la clase person en el índice 0')
    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise RuntimeError('No se pudo abrir el vídeo')
    args.output.mkdir(parents=True, exist_ok=True)
    results = []
    for frame in args.frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
        ok, image = cap.read()
        if not ok:
            raise RuntimeError(f'No se pudo leer el fotograma {frame}')
        start = time.perf_counter()
        a = PL.detect(current, image, settings, kwargs)
        b = PL.detect(generic, image, settings, {'imgsz': 1024, 'device': settings.device})
        a = a[(a.class_id != PL.BALL) & (a.confidence >= settings.person_conf)]
        b = b[(b.class_id == 0) & (b.confidence >= settings.person_conf)]
        for label, detections, color in [('actual', a, (0, 0, 255)), ('general', b, (255, 255, 0))]:
            out = image.copy()
            for box, cls, conf in zip(detections.xyxy, detections.class_id, detections.confidence):
                x1, y1, x2, y2 = np.round(box).astype(int)
                cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
                cv2.putText(out, f'{int(cls)}:{conf:.2f}', (x1, max(14, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, .5, color, 1)
            cv2.imwrite(str(args.output / f'{frame:06d}_{label}.jpg'), out)
        counts = {str(int(k)): int(v) for k, v in zip(*np.unique(a.class_id, return_counts=True))}
        results.append(dict(frame=frame, current_classes=counts, generic_persons=len(b)))
        print(frame, 'actual', counts, 'general personas', len(b), 's', round(time.perf_counter()-start, 1), flush=True)
    cap.release()
    (args.output / 'results.json').write_text(json.dumps(dict(backend=backend, results=results), indent=2))


if __name__ == '__main__':
    main()
