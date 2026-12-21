"""Inspección visual para partidos diurnos blanco contra amarillo con pantalón azul.
Solo usar si se conocen las equipaciones. Ninguna inferencia de nombre ni dorsal.
"""
from collections import defaultdict
import cv2
import numpy as np


def evidence(crop):
    if crop.shape[0]<32 or crop.shape[1]<9:
        return None
    h,s,v=cv2.split(cv2.cvtColor(cv2.resize(crop,(28,56)), cv2.COLOR_BGR2HSV))
    def ratio(mask,a,b):
        return float(mask[a:b,6:22].mean())
    yellow=ratio((h>=17)&(h<=36)&(s>30)&(v>140),8,28)
    blue=ratio((h>=100)&(h<=132)&(s>70)&(v>65),22,43)
    cyan=ratio((h>=75)&(h<100)&(s>30)&(v>130),8,28)
    white=ratio((s<45)&(v>165),8,36)
    if cyan>.12:
        return "ref"
    if yellow>.16 and (blue>.025 or yellow>.43):
        return "yellow"
    if white>.43 and yellow<.035 and blue<.05:
        return "white"
    return None


def inspect_kits(video, boxes, first, last, fps):
    cap=cv2.VideoCapture(str(video))
    cap.set(1,first)
    votes=defaultdict(list)
    try:
        for f in range(first,last+1):
            if not cap.grab():
                break
            if not boxes.get(f):
                continue
            ok,img=cap.retrieve()
            if not ok:
                continue
            for key,box in boxes[f].items():
                a,b,c,d=map(lambda x:max(0,int(x)),box)
                votes[key].append((f,evidence(img[b:d,a:c])))
    finally:
        cap.release()
    result={}
    for key,obs in votes.items():
        # Segmentos independientes al perder la pista. Los recortes sin
        # evidencia no votan y no autorizan un cambio de equipo.
        for group in np.split(np.arange(len(obs)),np.flatnonzero(np.diff([r[0] for r in obs])>.4*fps)+1):
            samples=[obs[i] for i in group]
            frames=np.array([f for f,_ in samples])
            grid=np.arange(frames[0],frames[-1]+1)
            lo=np.searchsorted(frames,grid-fps*.6)
            hi=np.searchsorted(frames,grid+fps*.6,side="right")
            def counts(category):
                acc=np.cumsum([0]+[int(v==category) for _,v in samples])
                return acc[hi]-acc[lo]
            total=hi-lo-counts(None)
            for name in ("white","yellow","ref"):
                mask=(total>=3)&(total>=.3*(hi-lo))&(counts(name)>=.8*total)
                for f in grid[mask]:
                    result[int(f),key]=name
    return result


def kit_segments(votes, white_team):
    by_id=defaultdict(list)
    colors={"white":white_team, "yellow":"B" if white_team=="A" else "A","ref":"R"}
    for (f,key),name in sorted(votes.items()):
        spans=by_id[key]
        if spans and spans[-1][1]==f-1 and spans[-1][2]==colors[name]:
            spans[-1][1]=f
        else:
            spans.append([f,f,colors[name]])
    return by_id
