"""Evaluación de alineación en planos centrales marcados de C01."""
import argparse
import json
from pathlib import Path
import sys
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analytics.midline import foreground_stripe, compare_midline
from analytics.calib_check import score_frame
from analytics.profile import from_profile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('video', 'reference', 'trial', 'marks', 'out'):
        parser.add_argument(name, type=Path)
    p = parser.parse_args()
    ref = json.loads(p.reference.read_text())
    pitch = from_profile(ref['meta']['profile'])
    homs = ref['homs']
    trial = json.loads(p.trial.read_text())
    cap = cv2.VideoCapture(str(p.video))
    results = []
    for frame, x, y in json.loads(p.marks.read_text()):
        cap.set(1, frame)
        ok, image = cap.read()
        if not ok or list(image.shape[1::-1]) != trial['size']:
            raise ValueError('Vídeo incompatible')
        stripe = foreground_stripe(image)
        row = dict(frame=frame, error_px=None, models={})
        if stripe is not None:
            row['error_px'] = abs(float(np.interp(y, stripe[:,1], stripe[:,0]))-x)
        matrices = {'previo': homs['H'][frame//homs['step']] if frame % homs['step']==0 else None}
        matrices.update({r['model']:r['H'] for r in trial['rows'] if r['frame']==frame})
        for name,H in matrices.items():
            if H is not None:
                row['models'][name] = dict(global_score=score_frame(image,np.asarray(H).reshape(3,3),pitch),
                    midline=compare_midline(stripe,H,pitch.length,image.shape[1]))
        results.append(row)
        print(row)
    cap.release()
    with p.out.open('x') as out:
        json.dump(results,out,indent=2,allow_nan=False)


if __name__ == '__main__':
    main()
