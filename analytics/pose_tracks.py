"""Trayectorias cortas en imagen. No convierten el índice temporal en dorsal."""
from collections import defaultdict
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


def camera_shift(prev, curr):
    """Desplazamiento aparente del fondo, en píxeles de la imagen reducida."""
    pts=cv2.goodFeaturesToTrack(prev, 220, .012, 10)
    if pts is None or len(pts)<12:
        return None
    dest,ok,_=cv2.calcOpticalFlowPyrLK(prev,curr,pts,None,winSize=(19,19),maxLevel=3)
    if dest is None:
        return None
    delta=(dest-pts)[ok.ravel()==1].reshape(-1,2)
    if len(delta)<12:
        return None
    median=np.median(delta,axis=0)
    inliers=np.linalg.norm(delta-median,axis=1)<2.5
    if inliers.sum()<max(10,.32*len(delta)):
        return None
    return np.median(delta[inliers],axis=0)


def patch(im, center, size):
    x,y=np.rint(center).astype(int)
    pixels=im[max(0,y-size):y+size,max(0,x-size):x+size]
    if not pixels.size:
        return np.zeros(3)
    return np.median(pixels.reshape(-1,3),axis=0)


def kit_vote(shirt, shorts):
    """Perfil explícito para blanco y amarillo/azul, árbitro celeste."""
    b,g,r=shirt
    v,w,u=shorts
    if g-r>23 and b-r>18 and g>120 and max(shorts)<150:
        return 'R'
    if (v-u>35 and v>w+6) or (min(g,r)-b>28 and min(g,r)>135):
        return 'B'
    if max(shorts)-min(shorts)<36 and min(shorts)>166 and min(shirt)>132:
        return 'A'
    return '?'


def observation(im,row,offset,profile):
    x1,y1,x2,y2,score=row['box']
    k=np.array(row['pose'])
    h=y2-y1
    if h<im.shape[0]*.036 or score<.095:
        return None
    shoulders,hips,knees,feet=[k[i:i+2] for i in [5,11,13,15]]
    if any(p[:,2].max()<.48 for p in (shoulders,hips,feet)):
        return None
    chest=shoulders[:,:2].mean(0)
    waist=hips[:,:2].mean(0)
    ankles=feet[feet[:,2]>.38,:2]
    bottom=ankles[:,1].max()
    if not (chest[1]<waist[1]<bottom and bottom-chest[1]>.34*h and y2-bottom<.28*h):
        return None
    # Centro entre tobillos. El borde inferior de la caja limita la altura de la suela.
    foot=np.array([ankles[:,0].mean(), min(y2,bottom+.074*h)])
    radius=max(2,round(h*.078))
    shirt=patch(im,.55*chest+.45*waist,radius)
    shorts=patch(im,.68*waist+.32*knees[:,:2].mean(0),radius)
    vote=kit_vote(shirt,shorts) if profile else '?'
    if profile:
        belt=patch(im,waist,radius)
        if max(belt)<148 and np.ptp(belt)<40 and min(shirt[:2])>165:
            vote='R'
        elif vote=='A' and min(belt)<195:
            vote='?'
        elif vote!='R' and min(shirt[1:])-shirt[0]>13 and shirt[1]>205 and min(belt)<228:
            vote='B'
    return dict(p=foot-offset,h=h,vote=vote,score=score,feature=np.r_[shirt,shorts])


def extract(video,meta,raw,profile):
    cap=cv2.VideoCapture(str(video))
    cap.set(1,meta['first'])
    old=None
    offset=np.zeros(2)
    offsets={}
    cuts=set()
    obs={}
    try:
        for f in range(meta['first'],meta['stop']):
            ok,im=cap.read()
            if not ok:
                raise IOError(f)
            small=cv2.cvtColor(cv2.resize(im,None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY)
            if old is not None:
                shift=camera_shift(old,small)
                if shift is None:
                    cuts.add(f)
                else:
                    offset=offset+2*shift
            old=small
            offsets[f]=offset
            if f in raw:
                obs[f]=[o for row in raw[f] if (o:=observation(im,row,offset,profile))]
    finally:
        cap.release()
    return offsets,cuts,obs


def team(rows):
    votes=[o['vote'] for _,o in rows if o['vote']!='?']
    if not votes:
        return '?'
    for name in ('R','A','B'):
        if votes.count(name)>=max(2,.7*len(votes)):
            return name
    return '?'


def associate(obs,cuts,fps):
    """Asignación uno a uno. Nunca unir a través de cortes o ausencias largas."""
    paths=[]
    active=[]
    previous=None
    for f,row in sorted(obs.items()):
        if previous is not None and any(g in cuts for g in range(previous+1,f+1)):
            active=[]
        previous=f
        active=[k for k in active if f-paths[k][-1][0]<=fps*.46]
        costs=np.full((len(active),len(row)+len(active)),.85)
        for a,k in enumerate(active):
            path=paths[k]
            last,p=path[-1]
            dt=(f-last)/fps
            pred=p['p']
            if len(path)>1:
                g,q=path[-min(len(path),4)]
                pred=pred+(pred-q['p'])*min(1.25,(f-last)/(last-g))
            color=team(path[-10:])
            for j,o in enumerate(row):
                h=(o['h']+p['h'])/2
                diff=abs(o['h']-p['h'])/h
                error=np.linalg.norm(pred-o['p'])/h
                if diff>.4 or error>.27+dt*2.35:
                    costs[a,j]=2
                    continue
                mismatch=color!='?' and o['vote'] not in ('?',color)
                look=np.mean(np.abs(o['feature']-p['feature']))/255
                costs[a,j]=error+.5*diff+.5*look+1.0*mismatch
        used=set()
        for a,j in zip(*linear_sum_assignment(costs)):
            if j<len(row) and costs[a,j]<.85:
                paths[active[a]].append((f,row[j]))
                used.add(j)
        for j,o in enumerate(row):
            if j not in used:
                active.append(len(paths))
                paths.append([(f,o)])
    return paths


def reconcile(paths,cuts,fps):
    """Resolver huecos en diferido solo con coincidencia mutua y color estable."""
    tracks=[]
    for path in paths:
        # Los desacuerdos sostenidos dividen la pista, sin intercambiar dorsales.
        start=0
        known='?'
        for j,(_,o) in enumerate(path):
            if o['vote']=='?':
                continue
            if known!='?' and o['vote']!=known and team(path[j:j+4])==o['vote']:
                tracks.append(path[start:j])
                start=j
            if known=='?' or j==start:
                known=o['vote']
        tracks.append(path[start:])
    tracks.sort(key=lambda t:t[0][0])
    candidates=defaultdict(list)
    for i,a in enumerate(tracks):
        if len(a)<2:
            continue
        f,p=a[-1]
        name=team(a[-9:])
        if name=='?':
            continue
        for j in range(i+1,len(tracks)):
            b=tracks[j]
            g,q=b[0]
            dt=(g-f)/fps
            if dt>.85:
                break
            if dt<=0 or len(b)<2 or team(b[:9])!=name or any(f<s<=g for s in cuts):
                continue
            if min(p['h'],q['h'])<.77*max(p['h'],q['h']):
                continue
            u,prev=a[-min(4,len(a))]
            v,nxt=b[min(3,len(b)-1)]
            residual=q['p']-p['p']-(g-f)*.5*((p['p']-prev['p'])/(f-u)+(nxt['p']-q['p'])/(v-g))
            err=np.linalg.norm(residual)/p['h']
            if err<.24+.56*dt and np.linalg.norm(q['p']-p['p'])/p['h']<.24+2.6*dt:
                candidates['out',i].append(j)
                candidates['in',j].append(i)
    for i in reversed(range(len(tracks))):
        dest=candidates['out',i]
        if len(dest)==1 and len(candidates['in',dest[0]])==1:
            tracks[i].extend(tracks[dest[0]])
            tracks[dest[0]]=[]
    return [t for t in tracks if t]


def project(paths,offsets):
    frames=defaultdict(list)
    for k,path in enumerate(paths):
        if len(path)<3 or max(o['score'] for _,o in path)<.24:
            continue
        times=np.array([f for f,_ in path])
        points=np.array([o['p'] for _,o in path])
        # Suavizar sin retrasar la cámara, solo dentro del tramo observado.
        smooth=points.copy()
        smooth[1:-1]=.25*points[:-2]+.5*points[1:-1]+.25*points[2:]
        for j,(f,o) in enumerate(path):
            label=team(path[max(0,j-8):j+9])
            end=times[j+1] if j+1<len(path) else f+1
            for g in range(f,end):
                p=smooth[j]
                if g>f:
                    p=p+(smooth[j+1]-p)*(g-f)/(end-f)
                x,y=p+offsets[g]
                frames[g].append(dict(track=k,x=round(x,2),y=round(y,2),
                                      team=label,observed=g==f))
    return frames
