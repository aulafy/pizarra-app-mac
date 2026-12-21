"""Paso 1: registrar entre sí fotogramas clave de una cámara que gira y hace zoom desde un punto fijo.
uso: registro.py ID cada_s  → reg_ID.npz (frames, R, f, k1, pares, residuos)"""
import sys, json, numpy as np, cv2, pandas as pd, time
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation as Rot
D="~/claude/match-analytics/"; ID,CADA=sys.argv[1],float(sys.argv[2]); W,H=960,540
cap=cv2.VideoCapture(f"{D}uploads/{ID}.mp4"); fps=cap.get(5); n=int(cap.get(7)); iw=cap.get(3); esc=W/iw; H=int(round(cap.get(4)*esc))
fr=np.arange(0,n-1,int(round(CADA*fps))); det=pd.read_csv(f"{D}output/{ID}/detections.csv"); gr=dict(list(det.groupby("frame")))
sift=cv2.SIFT_create(nfeatures=2500,contrastThreshold=.015); K=[];De=[];t0=time.time()
quiere=set(fr.tolist()); f=0; okf=[]
while True:
    if f in quiere: ok,im=cap.read()
    else: ok=cap.grab()
    if not ok: break
    if f in quiere:
        g=cv2.cvtColor(cv2.resize(im,(W,H),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY); m=np.full(g.shape,255,np.uint8)
        for q in (f,f-1,f+1):
            if q in gr:
                b=gr[q][["x1","y1","x2","y2"]].to_numpy()*esc
                for x1,y1,x2,y2 in b: cv2.rectangle(m,(int(x1-4),int(y1-4)),(int(x2+4),int(y2+5)),0,-1)
                break
        m[int(.88*H):,int(.86*W):]=0                      # logotipo de la emisora
        k,d=sift.detectAndCompute(g,m); K.append(np.float32([p.pt for p in k])); De.append(d); okf.append(f)
    f+=1
fr=np.array(okf); N=len(fr); print("fotogramas",N,"en",round(time.time()-t0),"s; puntos",int(np.median([len(k) for k in K])),flush=True)
bf=cv2.BFMatcher(); 
def par(i,j):
    if De[i] is None or De[j] is None: return None
    m=bf.knnMatch(De[i],De[j],k=2); m=[a for a,b in (x for x in m if len(x)==2) if a.distance<.72*b.distance]
    if len(m)<25: return None
    a=K[i][[x.queryIdx for x in m]]; b=K[j][[x.trainIdx for x in m]]; G,ok=cv2.findHomography(a,b,cv2.USAC_MAGSAC,2.0,maxIters=3000,confidence=.999)
    if G is None: return None
    ok=ok.ravel()>0
    if ok.sum()<25 or ok.mean()<.3: return None
    # reparto: no más de 40 puntos, repartidos por la imagen
    a,b=a[ok],b[ok]; c=(a[:,0]//80).astype(int)*100+(a[:,1]//60).astype(int); sel=[]
    for u in np.unique(c): sel+=list(np.flatnonzero(c==u)[:3])
    return G,a[sel],b[sel],int(ok.sum())
P={}
for s in (1,2,3):
    for i in range(N-s):
        r=par(i,i+s)
        if r: P[(i,i+s)]=r
rng=np.random.default_rng(0)
for i in range(N):                                         # cierres: con fotogramas lejanos al azar
    for j in rng.choice(N,14,replace=False):
        a,b=min(i,j),max(i,j)
        if b-a>3 and (a,b) not in P:
            r=par(a,b)
            if r: P[(a,b)]=r
print("pares",len(P),"consecutivos",sum((i,i+1) in P for i in range(N-1)),"de",N-1,round(time.time()-t0),"s",flush=True)
np.save(f"pares_{ID[-4:]}.npy",np.array([dict(fr=fr,P=P,W=W,H=H,fps=fps)],dtype=object),allow_pickle=True)
