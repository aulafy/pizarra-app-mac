"""Inspección de ventanas de un segundo con línea central visible, elegidas por el revisor."""
import argparse
import json
from pathlib import Path
import sys
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analytics.midline import foreground_stripe, compare_midline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('video', 'reference', 'out'):
        parser.add_argument(name, type=Path)
    parser.add_argument('centers', nargs='+', type=int)
    args = parser.parse_args()
    ref = json.loads(args.reference.read_text())
    homs = ref['homs']
    step = homs['step']
    half = int(ref['meta']['fps'] / (2 * step)) * step
    length = ref['meta']['pitch_m'][0]
    cap = cv2.VideoCapture(str(args.video))
    if not half or cap.get(7) != ref['meta']['frames'] or abs(cap.get(5)-ref['meta']['fps']) > .01:
        raise ValueError('Revisar el vídeo y el JSON')
    panels, rows = [], {}
    for center in args.centers:
        if center % step or center < half or center+half >= cap.get(7):
            raise ValueError(f'Centro inválido o desalineado con el paso {step}: {center}')
        cap.set(1, center-half)
        frames = []
        for offset in range(-half, half+1):
            index = center+offset
            ok, image = cap.read()
            if not ok:
                raise ValueError(index)
            if offset % step:
                continue
            stripe = foreground_stripe(image)
            H = homs['H'][index//step]
            result = compare_midline(stripe, H, length, image.shape[1])
            rows[index] = dict(paint=stripe is not None, projection=H is not None, check=result)
            if offset not in (-half,0,half):
                continue
            if stripe is not None:
                cv2.line(image, *np.rint(stripe).astype(int), (25,255,140), 6)
            thumb = cv2.resize(image,(384,216))
            for color, thickness in [((0,0,0),4), ((255,255,255),2)]:
                cv2.putText(thumb,str(index),(10,32),0,.8,color,thickness)
            frames.append(thumb)
        panels.append(np.hstack(frames))
    cap.release()
    summary = dict(samples=len(rows), paint=sum(r['paint'] for r in rows.values()),
                   comparable=sum(r['check'] is not None for r in rows.values()),
                   aligned=sum(r['check']['aligned'] for r in rows.values() if r['check']))
    print(summary)
    args.out.mkdir(exist_ok=False)
    (args.out/'report.json').write_text(json.dumps(dict(summary=summary, rows=rows), indent=2))
    if not cv2.imwrite(str(args.out/'review.jpg'),np.vstack(panels)):
        raise OSError(args.out)


if __name__ == '__main__':
    main()
