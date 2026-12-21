"""C08. Validar transferencia de anclas directas de otra secuencia del mismo partido."""
import argparse
import csv
import json
from pathlib import Path
import sys
import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from analytics.reference_pitch import extract,register,select
from analytics.midline import foreground_stripe
from analytics.bandmotion import motion,transported_median,jitter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['video','detections','source','marks','report']:
        parser.add_argument(name,type=Path)
    parser.add_argument('--start',type=int,required=True)
    parser.add_argument('--end',type=int,required=True)
    parser.add_argument('--stride',type=int,default=1)
    p = parser.parse_args()
    src = json.loads(p.source.read_text())
    v = cv2.VideoCapture(str(p.video))
    w,h = v.get(3),v.get(4)
    if not 0<=p.start<p.end<v.get(7) or abs(w/h-16/9)>.01 or abs(v.get(5)-src['fps'])>.01 or p.stride<1:
        parser.error('Vídeo o intervalo incompatible')
    keys = []
    for i in sorted(src['direct_frames']):
        if p.start<=i<=p.end:
            parser.error('Las referencias deben quedar fuera del intervalo evaluado')
        if not keys or i-keys[-1]>=round(src['fps']):
            keys.append(i)
    boxes = {}
    with p.detections.open() as f:
        for det in csv.DictReader(f):
            i = int(det['frame'])
            if i in keys or p.start-1<=i<=p.end+1:
                boxes.setdefault(i,[]).append(np.array([float(det[k]) for k in ('x1','y1','x2','y2')])*[960/w,540/h,960/w,540/h])
    def read(i):
        if int(v.get(1))!=i:
            v.set(1,i)
        ok,im = v.read()
        if not ok:
            raise OSError(i)
        frame = cv2.resize(im,(960,540),interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        feat = extract(gray,boxes.get(i) or boxes.get(i-1) or boxes.get(i+1,[]))
        return frame,gray,feat
    anchors = {i:(read(i)[2],np.array(src['calibration'][str(i)]['initial'])) for i in keys}
    raw,flow,provenance = {},{},{}
    previous = None
    for i in range(p.start,p.end+1,p.stride):
        frame,gray,feat = read(i)
        if previous is not None and p.stride==1:
            flow[i-1] = motion(previous,gray)
        previous = gray
        stripe = foreground_stripe(frame,225)
        if stripe is None:
            continue
        candidates = {}
        for k,(features,H) in anchors.items():
            warp = register(feat,features)
            if warp is not None:
                candidates[k] = H @ warp
        choice = select(candidates,stripe,105)
        if choice:
            raw[i],key,votes = choice
            provenance[i] = dict(source=key,agree=votes)
    v.release()
    smooth = transported_median(raw,flow)
    checks = []
    for k,point in json.loads(p.marks.read_text()).items():
        i = int(k)
        if i not in raw:
            continue
        q = np.linalg.solve(smooth[i],[52.5,0,1])
        checks.append(dict(frame=i,error_px=float(np.linalg.norm((q[:2]/q[2]-point)*[w/960,h/540]))))
    report = dict(start=p.start,end=p.end,samples=len(range(p.start,p.end+1,p.stride)),fps=src['fps'],
                  stride=p.stride,anchors=keys,direct_frames=[],added_frames=sorted(raw),
                  checks=checks,drift=[jitter(c,flow) for c in (raw,smooth)],provenance=provenance,
                  calibration={i:dict(initial=H.tolist(),smooth=smooth[i].tolist()) for i,H in raw.items()})
    print(keys,len(raw),checks,report['drift'])
    with p.report.open('x') as out:
        json.dump(report,out,indent=2,allow_nan=False)


if __name__ == '__main__':
    main()
