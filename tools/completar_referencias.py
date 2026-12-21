"""C08. Cubrir huecos entre referencias verificadas sin extrapolar en los extremos."""
import argparse
import json
from pathlib import Path
import sys
import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from analytics.midline import foreground_stripe
from analytics.bandmotion import motion,bridge_gaps,transported_median,jitter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['video','source','marks','report']:
        parser.add_argument(name,type=Path)
    parser.add_argument('--cuts',type=int,nargs='*',default=[])
    p = parser.parse_args()
    src = json.loads(p.source.read_text())
    v = cv2.VideoCapture(str(p.video))
    w,h = v.get(3),v.get(4)
    if src['stride']!=1 or abs(w/h-16/9)>.01 or abs(v.get(5)-src['fps'])>.01 or src['end']>=v.get(7):
        parser.error('Vídeo o intervalo incompatible')
    v.set(1,src['start'])
    raw = {int(i):np.array(row['initial']) for i,row in src['calibration'].items()}
    stripes,flow = {},{}
    prev = None
    for i in range(src['start'],src['end']+1):
        ok,im = v.read()
        if not ok:
            raise OSError(i)
        frame = cv2.resize(im,(960,540),interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        if prev is not None and i not in p.cuts:
            flow[i-1] = motion(prev,gray)
        prev = gray
        if i not in raw:
            stripes[i] = foreground_stripe(frame,225)
    v.release()
    extra,gaps = bridge_gaps(raw,flow,stripes,src['fps'],105,cuts=p.cuts)
    combined = {**raw,**extra}
    smooth = transported_median(combined,flow)
    checks = []
    for k,point in json.loads(p.marks.read_text()).items():
        i = int(k)
        if i not in smooth:
            continue
        q = np.linalg.solve(smooth[i],[52.5,0,1])
        checks.append(dict(frame=i,interpolated=i in extra,error_px=float(np.linalg.norm((q[:2]/q[2]-point)*[w/960,h/540]))))
    src.update(gaps=gaps,cuts=p.cuts,added_frames=sorted(combined),checks=checks,
               interpolated=sorted(extra),drift=[jitter(c,flow) for c in (combined,smooth)],
               calibration={i:dict(initial=H.tolist(),smooth=smooth[i].tolist()) for i,H in combined.items()})
    print(len(raw),len(extra),checks,src['drift'])
    with p.report.open('x') as out:
        json.dump(src,out,indent=2,allow_nan=False)


if __name__ == '__main__':
    main()
