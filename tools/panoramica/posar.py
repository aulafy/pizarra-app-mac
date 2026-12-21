"""Postura de un fotograma cualquiera contra los fotogramas clave, y de imagen a campo. Comprobación con los puntos marcados a mano."""
from lente import *
import sys,json,numpy as np,cv2
from scipy.spatial.transform import Rotation as Rot
from scipy.optimize import least_squares
D="~/claude/match-analytics/"
class Camara:
    def __init__(s,ID,V):
        s.ID=ID; x=V; g=np.load(f"giro_{x}.npz"); n=np.load(f"nivel_{x}.npz"); s.q=np.load(f"campo_{x}.npz")["q"]; s.W,s.H,s.k1,s.fr,s.f=int(g["W"]),int(g["H"]),np.atleast_1d(g["k1"]),g["frames"],g["f"]
        s.R=Rot.from_rotvec(g["rv"]).as_matrix()@n["B"].T; s.cap=cv2.VideoCapture(f"{D}uploads/{ID}.mp4"); s.sift=cv2.SIFT_create(nfeatures=2500,contrastThreshold=.015); s.memo={}
    def rasgos(s,f):
        if f not in s.memo:
            s.cap.set(1,int(f)); ok,im=s.cap.read(); g=cv2.cvtColor(cv2.resize(im,(s.W,s.H),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY); k,d=s.sift.detectAndCompute(g,None); s.memo[f]=(np.float32([p.pt for p in k]),d)
        return s.memo[f]
    def rayo(s,p,f): 
        p=np.asarray(p,float)-[s.W/2,s.H/2]; v=np.c_[mapa(p,s.k1,s.W)/f,np.ones(len(p))]; return v/np.linalg.norm(v,axis=1,keepdims=True)
    def postura(s,f,vecinos=4):
        j=np.argsort(np.abs(s.fr-f))[:vecinos]; ka,da=s.rasgos(f); A=[];V=[];F=[]
        for i in j:
            kb,db=s.rasgos(int(s.fr[i])); m=[a for a,b in cv2.BFMatcher().knnMatch(da,db,k=2) if a.distance<.72*b.distance]
            if len(m)<25: continue
            a=ka[[x.queryIdx for x in m]]; b=kb[[x.trainIdx for x in m]]; G,ok=cv2.findHomography(a,b,cv2.USAC_MAGSAC,2.); ok=ok.ravel()>0
            if ok.sum()<25: continue
            A.append(a[ok]); V.append(s.rayo(b[ok],s.f[i])@s.R[i]); F+=[s.f[i]]
        if not A: return None
        A=np.concatenate(A); V=np.concatenate(V); i=j[0]; r0=Rot.from_matrix(s.R[i])
        fun=lambda z:((Rot.from_rotvec(z[:3])*r0).apply(V)-s.rayo(A,np.exp(z[3]))).ravel()*np.exp(z[3])
        z=least_squares(fun,np.r_[0,0,0,np.log(np.median(F))],loss="soft_l1",f_scale=1.5,x_scale=[.01,.01,.01,.01]).x
        return (Rot.from_rotvec(z[:3])*r0).as_matrix(),np.exp(z[3])
    def a_campo(s,pts,R,f,ancho):
        """píxeles del vídeo original -> metros"""
        v=s.rayo(np.asarray(pts,float)*s.W/ancho,f)@R; Cx,Cy,h,yaw,t1,t2,L,Wd,e,bo=s.q          # rayo en la referencia nivelada
        az=np.arctan2(v[:,0],v[:,2])/e; t=v[:,1]/np.hypot(v[:,0],v[:,2])/e; d=np.c_[np.sin(az),t,np.cos(az)]
        d=d@Rot.from_rotvec([t1,0,t2]).as_matrix()@Rot.from_euler("y",yaw).as_matrix(); dd=np.where(d[:,1]>1e-4,d[:,1],np.nan); k=h/dd
        for _ in range(6 if bo else 0): k=(h-bo*(1-((Cy+k*d[:,2]-Wd/2)/(Wd/2))**2))/dd
        return np.c_[Cx+k*d[:,0],Cy+k*d[:,2]]
if __name__=="__main__":
    ID=sys.argv[1]; c=Camara(ID,sys.argv[2]); L,W=c.q[6],c.q[7]; m=next(x for x in json.load(open(D+"web/data/matches.json")) if x["id"]==ID); print("campo %.1f x %.1f, cámara a %.2f m de alto"%(L,W,c.q[2]))
    sitio={"mid_t":(L/2,W),"cc_t":(L/2,W/2+9.15),"cc_b":(L/2,W/2-9.15),"cc_l":(L/2-9.15,W/2),"cc_r":(L/2+9.15,W/2)}; E=[]
    for a in m["calibration"]["anchors"]:
        R,f=c.postura(a["frame"]); P=c.a_campo([(p["x"],p["y"]) for p in a["points"]],R,f,1920)
        for p,z in zip(a["points"],P):
            if p["id"] in sitio: e=np.hypot(*(z-sitio[p["id"]]))
            elif "medio" in p["id"]: e=abs(z[0]-L/2)
            else: e=abs(z[1])
            E.append(e); print(a["frame"],p["id"],z.round(2),"error %.2f m"%e,"f %.0f"%f)
    print("puntos",len(E),"mediana %.2f m, máximo %.2f m"%(np.median(E),max(E)))
