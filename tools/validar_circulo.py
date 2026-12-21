"""Ajuste global a la pintura con validación en fotogramas separados."""
import json
from pathlib import Path
import sys
import cv2
import numpy as np
from scipy.optimize import differential_evolution


def correction(params):
    sx,sy,k = params
    centre = np.array([[1,0,52.5],[0,1,0],[0,0,1.]])
    return centre @ np.array([[sx,0,0],[0,sy,0],[0,k/34,1]]) @ np.linalg.inv(centre)


def main(comparison,extra,out):
    r = json.loads(comparison.read_text())['review']
    raw = {int(i):row['robust'] for i,row in r['rows'].items()}
    raw.update({int(i):row['H'] for i,row in json.loads(extra.read_text()).items()})
    new = json.loads((out/'extra.json').read_text())
    raw.update({int(i):row['H'] for i,row in new.items()})
    keys = sorted(raw)
    scale = np.array([[960/r['width'],0,480/r['width']-.5],[0,540/r['height'],270/r['height']-.5],[0,0,1]])
    inv = scale @ np.linalg.inv(np.array([raw[i] for i in keys]).reshape(-1,3,3))
    with np.load(out/'paint.npz') as masks:
        dist = np.stack([cv2.distanceTransform(1-masks[str(i)],cv2.DIST_L2,5) for i in keys])
    t = np.linspace(0,2*np.pi,240,endpoint=False)
    circle = np.stack([52.5+9.15*np.cos(t),34+9.15*np.sin(t),np.ones_like(t)])
    def errors(params,ids):
        q = inv[ids] @ (correction(params) @ circle)
        x,y = np.rint(q[:,:2]/q[:,2:]).astype(int).transpose(1,0,2)
        visible = (x>=0)&(x<960)&(y>=115)&(y<255)
        d = dist[ids[:,None],np.clip(y-115,0,139),np.clip(x,0,959)]
        return d,visible
    train = np.array([j for j,i in enumerate(keys) if i%5==2 and i not in (2400,2440) and str(i) not in new])
    test = np.array([j for j in range(len(keys)) if j not in set(train)])
    def score(params):
        d,vis = errors(params,train)
        return -np.mean(vis/(1+(d/2)**2))
    fit = differential_evolution(score,[(.75,1.25),(.7,1.3),(-.19,.19)],seed=4,tol=.0002)
    print(fit.x)
    for ids in (test,np.array([keys.index(int(i)) for i in new]),np.array([keys.index(2400)])):
        for p in ([1,1,0],fit.x):
            d,v = errors(p,ids)
            side = v & (np.abs(np.cos(t))>.98)
            print(len(ids),np.median(d[v]),np.mean(d[v]<=2),np.mean(v),np.median(d[side]),np.mean(d[side]<=2))
    adjust = np.linalg.inv(correction(fit.x))
    records = {i:dict(H=(adjust@np.array(raw[i]).reshape(3,3)).ravel().tolist()) for i in keys}
    (out/'added.json').write_text(json.dumps(records,allow_nan=False))


if __name__ == '__main__':
    main(*map(Path,sys.argv[1:]))
