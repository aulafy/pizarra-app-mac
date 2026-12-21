"""C09. Comparar series en cuadros comunes y con correspondencias ORB fuera de jugadores."""
import argparse
import csv
import json
from pathlib import Path
import sys
import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from analytics.bandmotion import motion,robust_series,jitter


def orb_pairs(a,b):
    if a[1] is None or b[1] is None:
        return None
    matches = cv2.BFMatcher(cv2.NORM_HAMMING,crossCheck=True).match(a[1],b[1])
    matches = [m for m in matches if m.distance<38]
    if len(matches)<12:
        return None
    x = np.float32([a[0][m.queryIdx].pt for m in matches])
    y = np.float32([b[0][m.trainIdx].pt for m in matches])
    H,ok = cv2.findHomography(x,y,cv2.RANSAC,2)
    if H is None or ok.sum()<12 or ok.mean()<.55:
        return None
    return x[ok.ravel()>0],y[ok.ravel()>0]


def stats(values):
    return dict(n=len(values),p50=float(np.median(values)),p95=float(np.percentile(values,95))) if values else None


def measure(series,flow,pairs,marks,scale):
    distances,errors = [],[]
    for i,(a,b) in pairs.items():
        if i not in series or i+1 not in series:
            continue
        x = cv2.perspectiveTransform(a[None],series[i])[0]
        y = cv2.perspectiveTransform(b[None],series[i+1])[0]
        distances.extend(np.linalg.norm(x-y,axis=1).tolist())
    for k,point in marks.items():
        if int(k) in series:
            q = np.linalg.solve(series[int(k)],[52.5,0,1])
            errors.append(np.linalg.norm((q[:2]/q[2]-point)*scale))
    return dict(frames=len(series),drift=jitter(series,flow),orb=stats(distances),cross_px=stats(errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['video','detections','marks','baseline','candidate','output']:
        parser.add_argument(name,type=Path)
    p = parser.parse_args()
    base,src,marks = [json.loads(path.read_text()) for path in (p.baseline,p.candidate,p.marks)]
    clip_id = p.video.stem
    v = cv2.VideoCapture(str(p.video))
    w,h = v.get(3),v.get(4)
    if (any(base[k]!=src[k] for k in ('start','end','fps','samples')) or
            abs(v.get(5)-src['fps'])>.01 or src['end']>=v.get(7) or abs(w/h-16/9)>.01):
        parser.error('Vídeo o intervalo incompatible')
    boxes = {}
    with p.detections.open() as f:
        for det in csv.DictReader(f):
            i = int(det['frame'])
            if src['start']-1<=i<=src['end']+1:
                boxes.setdefault(i,[]).append(np.array([float(det[k]) for k in ('x1','y1','x2','y2')])*[960/w,540/h,960/w,540/h])
    total = int(v.get(7))
    orb = cv2.ORB_create(nfeatures=1600,fastThreshold=6)
    v.set(1,src['start'])
    flow,pairs = {},{}
    prev = None
    cuts = set(base.get('cuts',[])+src.get('cuts',[]))
    for i in range(src['start'],src['end']+1):
        ok,im = v.read()
        if not ok:
            raise OSError(i)
        gray = cv2.cvtColor(cv2.resize(im,(960,540),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY)
        mask = np.zeros_like(gray)
        mask[145:475,15:945] = 255
        for j in (i-1,i,i+1):
            for x1,y1,x2,y2 in boxes.get(j,[]):
                cv2.rectangle(mask,(int(x1)-12,int(y1)-12),(int(x2)+12,int(y2)+12),0,-1)
        features = orb.detectAndCompute(gray,mask)
        if prev is not None and i not in cuts:
            flow[i-1] = motion(prev,gray)
            pair = orb_pairs(last,features)
            if pair is not None:
                pairs[i-1] = pair
        prev,last = gray,features
    v.release()
    def series(data,key):
        return {int(i):np.array(row[key]) for i,row in data['calibration'].items()}
    raw = series(src,'initial')
    robust = robust_series(raw,flow,src['fps'])
    variants = dict(baseline=series(base,'smooth'),current=series(src,'smooth'),robust=robust)
    common = set.intersection(*(set(d) for d in variants.values()))
    report = {}
    for key,d in variants.items():
        report[key] = {label:measure({i:d[i] for i in ids},flow,pairs,marks,[w/960,h/540])
                       for label,ids in [('common',common),('all',set(d))]}
    print(json.dumps(report))
    with p.output.open('x') as out:
        scale = np.array([[960/w,0,480/w-.5],[0,540/h,270/h-.5],[0,0,1]])
        direct = set(src.get('direct_frames',[]))
        def origin(i):
            if i in direct:
                return 'direct'
            return 'reference' if str(i) in src.get('provenance',{}) else 'interpolated'
        review = dict(format='pizarra-calibration-1',clip=clip_id,width=int(w),height=int(h),
                      frames=total,fps=src['fps'],start=src['start'],end=src['end'],pitch=[105,68],
                      rows={i:dict(origin=origin(i),current=(variants['current'][i]@scale).ravel().tolist(),
                                   robust=(H@scale).ravel().tolist()) for i,H in robust.items()})
        json.dump(dict(metrics=report,review=review),out,allow_nan=False)


if __name__ == '__main__':
    main()
