"""Dibuja las líneas del perfil sobre fotogramas con homografía existente.

Ejemplo: .venv/bin/python tools/overlay.py CLIP --frames 0 1000 2000
Las imágenes se guardan en output/CLIP/overlays; no recalcula la calibración.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analytics.fixedcal import segments_for  # noqa: E402
from analytics.profile import from_meta  # noqa: E402


def draw_overlay(image, H, pitch):
    """Proyecta segmentos cortos para evitar unir puntos a través del horizonte."""
    inverse = np.linalg.inv(np.asarray(H, dtype=float))
    height, width = image.shape[:2]
    result = image.copy()
    for axis, value, start, end in segments_for(pitch):
        values = np.linspace(start, end, max(2, int(np.ceil((end - start) / .25)) + 1))
        xy = np.column_stack((np.full_like(values, value), values)) if axis == 'x' else np.column_stack((values, np.full_like(values, value)))
        projected = np.column_stack((xy, np.ones(len(xy)))) @ inverse.T
        for a, b in zip(projected[:-1], projected[1:]):
            # No dibujar segmentos que cruzan el horizonte de la homografía.
            if a[2] * b[2] <= 0 or min(abs(a[2]), abs(b[2])) < 1e-10:
                continue
            p, q = a[:2] / a[2], b[:2] / b[2]
            if not np.isfinite([*p, *q]).all() or max(abs(p).max(), abs(q).max()) > 1e6:
                continue
            visible, p1, p2 = cv2.clipLine((0, 0, width, height), tuple(np.round(p).astype(int)), tuple(np.round(q).astype(int)))
            if visible:
                cv2.line(result, p1, p2, (0, 0, 255), max(2, height // 540), cv2.LINE_AA)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('clip', help='Identificador del partido')
    parser.add_argument('--frames', type=int, nargs='+', required=True, help='Fotogramas exactos (desde 0)')
    parser.add_argument('--video', type=Path, help='Vídeo fuente; por defecto uploads/CLIP.mp4')
    parser.add_argument('--raw', action='store_true', help='Usar homografías crudas, sin filtro ni suavizado')
    parser.add_argument('--dest', type=Path, help='Directorio de salida')
    args = parser.parse_args()
    out = ROOT / 'output' / args.clip
    meta = json.loads((out / 'meta.json').read_text())
    if args.raw:
        import pandas as pd
        table = pd.read_csv(out / 'homographies.csv')
        homs = {int(row.frame): np.array([getattr(row, f'h{i}') for i in range(9)]).reshape(3, 3)
                for row in table.itertuples()}
    else:
        with np.load(out / 'homs_final.npz') as data:
            homs = {int(f): h for f, h in zip(data['frames'], data['H'])}
    missing = [f for f in args.frames if f not in homs]
    if missing:
        parser.error(f'No hay homografía exacta para estos fotogramas: {missing}')
    cap = cv2.VideoCapture(str(args.video or ROOT / 'uploads' / f'{args.clip}.mp4'))
    if not cap.isOpened():
        parser.error('No se pudo abrir el vídeo')
    dest = args.dest or out / 'overlays'
    dest.mkdir(parents=True, exist_ok=True)
    try:
        for frame in args.frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
            ok, img = cap.read()
            if not ok:
                raise RuntimeError(f'No se pudo leer el fotograma {frame}')
            result = draw_overlay(img, homs[frame], from_meta(meta))
            cv2.putText(result, f'frame {frame} | ' + ('CRUDA SIN VALIDAR' if args.raw else 'calibracion final'),
                        (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)
            path = dest / f'{frame:08d}.jpg'
            if not cv2.imwrite(str(path), result):
                raise RuntimeError(f'No se pudo guardar {path}')
            print(path)
    finally:
        cap.release()


if __name__ == '__main__':
    main()
