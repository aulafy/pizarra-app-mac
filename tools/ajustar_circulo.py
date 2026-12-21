"""C15. Plano central confirmado, incluida la franja que sale por el lateral."""
import json
from pathlib import Path
import sys
import cv2
import numpy as np
from recuperar_intervalos import extract,register,select


from analytics.bandmotion import motion


def stripe(im):
    light = im.min(axis=2)
    ridge = cv2.morphologyEx(light,cv2.MORPH_TOPHAT,np.ones((1,25),np.uint8))
    mask = np.uint8((ridge>35)&(light>120))*255
    mask[:140] = 0
    lines = cv2.HoughLinesP(mask,1,np.pi/360,55,minLineLength=110,maxLineGap=20)
    if lines is None:
        return None
    valid = [l for l in lines.reshape(-1,4) if abs(l[3]-l[1])>max(100,abs(l[2]-l[0]))]
    if valid:
        return max(valid,key=lambda l:abs(l[3]-l[1])).reshape(2,2)


def main(video,comparison,extra,detections,out):
    r = json.loads(comparison.read_text())['review']
    cap = cv2.VideoCapture(str(video))
    w,h = r['width'],r['height']
    if (video.stem != r['clip'] or (cap.get(3),cap.get(4)) != (w,h)
            or abs(cap.get(5)-r['fps']) > .001 or cap.get(7) != r['frames']):
        raise ValueError('Vídeo incompatible')
    boxes = json.loads(detections.read_text())['boxes']
    scale = np.array([[960/w,0,480/w-.5],[0,540/h,270/h-.5],[0,0,1]])
    raw = {int(i):row['robust'] for i,row in r['rows'].items()}
    raw.update({int(i):row['H'] for i,row in json.loads(extra.read_text()).items()})
    refs = {i:np.array(H).reshape(3,3) @ np.linalg.inv(scale) for i,H in raw.items()}
    keys = range(r['start'],r['end']+1)
    gaps = [i for i in keys if i not in refs]
    anchors = {i:sorted((j for j in refs if abs(j-i)<=40),key=lambda j:abs(j-i))[:10] for i in gaps}
    needed = set(gaps).union(*anchors.values())
    features, stripes, paint = {}, {}, {}
    cap.set(1,r['start'])
    flow = {}
    prev = None
    for i in keys:
        ok,im = cap.read()
        if not ok:
            raise OSError(i)
        im = cv2.resize(im,(960,540),interpolation=cv2.INTER_AREA)
        mask = [np.array(b[1:5])*[960/w,540/h,960/w,540/h] for b in (boxes[i] or boxes[i-1] or [])]
        gray = cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
        if prev is not None and any(abs(k-i)<=24 for k in gaps):
            flow[i-1] = motion(prev,gray)
        prev = gray
        if i in needed:
            features[i] = extract(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),mask)
        if i in gaps:
            stripes[i] = stripe(im)
        light = im.min(axis=2)
        ridge = cv2.morphologyEx(light,cv2.MORPH_TOPHAT,np.ones((9,9),np.uint8))
        pixels = np.uint8((ridge>24)&(light>110))
        for x,y,u,v in mask:
            cv2.rectangle(pixels,(int(x)-3,int(y)-3),(int(u)+3,int(v)+3),0,-1)
        paint[i] = pixels[115:255]
    cap.release()
    added = {}
    for i in gaps:
        candidates = {}
        for j in anchors[i]:
            warp = register(features[i],features[j])
            if warp is not None:
                candidates[j] = refs[j] @ warp
        choice = select(candidates,stripes[i],105)
        if not choice:
            for j in anchors[i]:
                H = refs[j]
                step = 1 if j<i else -1
                for k in range(j,i,step):
                    M = flow.get(min(k,k+step))
                    if M is None:
                        break
                    H = H @ (np.linalg.inv(M) if step==1 else M)
                else:
                    candidates.setdefault(j,H)
            choice = select(candidates,stripes[i],105)
        if not choice:
            print(i,len(candidates),stripes[i])
        if choice:
            H,key,votes = choice
            added[i] = dict(H=(H@scale).ravel().tolist(),anchor=key,votes=votes)
    print(len(added),sorted(added))
    (out/'extra.json').write_text(json.dumps(added,allow_nan=False))
    np.savez_compressed(out/'paint.npz',**{str(i):p for i,p in paint.items()})


if __name__ == '__main__':
    main(*map(Path,sys.argv[1:]))
