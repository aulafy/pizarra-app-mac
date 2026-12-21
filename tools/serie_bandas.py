"""C06. Medir cobertura y coherencia de las calibraciones entre dos anclas cercanas."""
import argparse
import json
from pathlib import Path
import sys
import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from analytics.bandcal import estimate
from analytics.midline import foreground_stripe
from analytics.bandmotion import motion,anchor_consensus,bridge_gaps,jitter,transported_median


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video')
    parser.add_argument('marks',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--start',type=int,required=True)
    parser.add_argument('--end',type=int,required=True)
    parser.add_argument("--cuts",type=int,nargs="*",default=[])
    parser.add_argument("--consensus",action="store_true")
    p = parser.parse_args()
    v = cv2.VideoCapture(p.video)
    fps = v.get(5)
    w,h = v.get(3),v.get(4)
    if not 0<=p.start<p.end<v.get(7) or abs(w/h-16/9)>.01:
        parser.error('Intervalo o formato de vídeo inválido')
    v.set(1,p.start)
    S = np.array([[960/w,0,480/w-.5],[0,540/h,270/h-.5],[0,0,1]])
    raw,flow,stripes = {},{},{}
    prev = None
    for i in range(p.start,p.end+1):
        ok,im = v.read()
        if not ok:
            raise OSError(i)
        gray = cv2.cvtColor(cv2.resize(im,(960,540),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY)
        if prev is not None and i not in p.cuts:
            flow[i-1] = motion(prev,gray)
        prev = gray
        stripe = foreground_stripe(im,225)
        if stripe is not None:
            stripes[i] = (stripe+.5)*[960/w,540/h]-.5
        H = estimate(im,stripe,105,68,9.15,near=True,distributed=True)
        if H is not None:
            raw[i] = H @ np.linalg.inv(S)
    v.release()
    detected = len(raw)
    if p.consensus:
        raw = anchor_consensus(raw,flow)
    extra,diagnostics = bridge_gaps(raw,flow,stripes,fps,105,cuts=p.cuts)
    keys = sorted(raw)
    all_frames = {**raw,**extra}
    smooth = transported_median(all_frames,flow)
    rows = []
    for key,point in json.loads(p.marks.read_text()).items():
        i = int(key)
        H = raw.get(i,extra.get(i))
        if H is None:
            continue
        q = np.linalg.solve(H,[52.5,0,1])
        r = np.linalg.solve(smooth[i],[52.5,0,1])
        rows.append(dict(frame=i,direct=i in raw,
                         error_px=float(np.linalg.norm((q[:2]/q[2]-point)*[w/960,h/540])),
                         smooth_px=float(np.linalg.norm((r[:2]/r[2]-point)*[w/960,h/540]))))
    report = dict(detected=detected,samples=p.end-p.start+1,fps=fps,direct=len(raw),added=len(extra),
                  flow=sum(t is not None for t in flow.values()),checks=rows)
    report['drift'] = [jitter(matrices,flow) for matrices in (all_frames,smooth)]
    print(report)
    report.update(start=p.start,end=p.end,cuts=p.cuts,gaps=diagnostics)
    report['calibration'] = {i:dict(initial=all_frames[i].tolist(),smooth=smooth[i].tolist()) for i in all_frames}
    report['direct_frames'] = keys
    report['added_frames'] = sorted(extra)
    with p.output.open('x') as out:
        json.dump(report,out,indent=2,allow_nan=False)


if __name__ == '__main__':
    main()
