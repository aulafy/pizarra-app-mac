"""Evalúa huecos interiores de C09 sin modificar el análisis ni sus métricas."""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analytics.bandmotion import motion, interpolate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('video', 'comparison', 'controls'):
        parser.add_argument(key, type=Path)
    p = parser.parse_args()
    r = json.loads(p.comparison.read_text())['review']
    marks = json.loads(p.controls.read_text())
    cap = cv2.VideoCapture(str(p.video))
    w,h = r['width'],r['height']
    if (p.video.stem != r['clip'] or (cap.get(3),cap.get(4)) != (w,h)
            or abs(cap.get(5)-r['fps']) > .001 or cap.get(7) != r['frames']):
        parser.error('Vídeo incompatible')
    scale = np.array([[960/w,0,480/w-.5],[0,540/h,270/h-.5],[0,0,1]])
    rows = {int(i):row for i,row in r['rows'].items() if row['origin'] != 'interpolated'}
    def read():
        ok, image = cap.read()
        if not ok:
            raise OSError('Vídeo incompleto')
        return cv2.cvtColor(cv2.resize(image,(960,540),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY)

    keys = sorted(rows)
    for a,b in zip(keys,keys[1:]):
        if not 1 < b-a <= 2*r['fps']:
            continue
        if not cap.set(1,a):
            raise OSError(a)
        prev = read()
        flow = []
        for _ in range(a,b):
            image = read()
            flow.append(motion(prev,image))
            prev = image
        def anchor(i):
            return np.array(rows[i]['robust']).reshape(3,3) @ np.linalg.inv(scale)
        recovered = interpolate(anchor(a),anchor(b),flow)
        errors = {}
        for j,H in recovered.items():
            i = a+j
            if str(i) in marks:
                q = np.linalg.solve(H,[52.5,0,1])
                errors[i] = round(float(np.linalg.norm((q[:2]/q[2]-marks[str(i)])*[w/960,h/540])),2)
        print(a+1,b-1,'fallos de flujo',sum(x is None for x in flow),
              'candidatos',len(recovered),'control px',errors)
    cap.release()


if __name__ == '__main__':
    main()
