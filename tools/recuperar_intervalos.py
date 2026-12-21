"""C14: recuperar planos centrales con consenso de referencias cercanas."""
from pathlib import Path
import json
import sys
import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from analytics.reference_pitch import extract, register, select
from analytics.midline import foreground_stripe


def recover(video, comparison, dest, detections):
    r = json.loads(comparison.read_text())['review']
    cap = cv2.VideoCapture(str(video))
    w,h = r['width'],r['height']
    if (video.stem != r['clip'] or (cap.get(3),cap.get(4)) != (w,h)
            or abs(cap.get(5)-r['fps']) > .001 or cap.get(7) != r['frames']):
        raise ValueError('Vídeo incompatible')
    boxes = json.loads(detections.read_text())['boxes']
    scale = np.array([[960/w,0,480/w-.5],[0,540/h,270/h-.5],[0,0,1]])
    refs = {int(i):np.array(row['robust']).reshape(3,3) @ np.linalg.inv(scale)
            for i,row in r['rows'].items() if row['origin'] != 'interpolated'}
    gaps = [i for i in range(r['start'],r['end']+1) if str(i) not in r['rows']]
    anchors = {}
    for i in gaps:
        keys = []
        for j in sorted(refs,key=lambda j:abs(i-j)):
            if abs(i-j)<=60 and all(abs(j-k)>=4 for k in keys):
                keys.append(j)
            if len(keys)==6:
                break
        anchors[i] = keys
    needed = set(gaps).union(*anchors.values())
    features, stripes = {}, {}
    cap.set(1,r['start'])
    for i in range(r['start'],r['end']+1):
        ok,im = cap.read()
        if not ok:
            raise OSError(i)
        if i not in needed:
            continue
        im = cv2.resize(im,(960,540),interpolation=cv2.INTER_AREA)
        if i in gaps:
            stripes[i] = foreground_stripe(im,300)
        mask = [np.array(b[1:5])*[960/w,540/h,960/w,540/h] for b in (boxes[i] or boxes[i-1] or [])]
        features[i] = extract(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),mask)
    cap.release()
    added = {}
    for i in gaps:
        candidates = {}
        for j in anchors[i]:
            warp = register(features[i],features[j])
            if warp is not None:
                candidates[j] = refs[j] @ warp
        choice = select(candidates,stripes[i],105)
        if choice:
            H,key,votes = choice
            added[i] = dict(H=(H@scale).ravel().tolist(),anchor=key,votes=votes)
    print(len(added),sorted(added))
    (dest/'added.json').write_text(json.dumps(added,allow_nan=False))


if __name__ == '__main__':
    recover(*map(Path,sys.argv[1:]))
