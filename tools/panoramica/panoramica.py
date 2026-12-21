"""Panorámica (cilíndrica) mediana sin jugadores, por franjas para no gastar memoria. uso: panoramica.py ID V"""
from lente import *
import sys,numpy as np,cv2,pandas as pd,warnings
from scipy.spatial.transform import Rotation as Rot
warnings.filterwarnings("ignore"); D="~/claude/match-analytics/"; ID,V=sys.argv[1:3]; d=np.load(f"giro_{V}.npz"); W,H,f,k1,fr=int(d["W"]),int(d["H"]),d["f"],np.atleast_1d(d["k1"]),d["frames"]; k1=np.r_[k1,np.zeros(6-len(k1))]
R=Rot.from_rotvec(d["rv"]).as_matrix(); der=R[:,0]; _,sv,Vt=np.linalg.svd(der); up=Vt[2]; down=R[:,1].mean(0); up=up if up@down>0 else -up
fwd=R[:,2].mean(0); fwd-=fwd@up*up; fwd/=np.linalg.norm(fwd); B=np.stack([np.cross(up,fwd),up,fwd]); Rn=R@B.T
yaw=np.degrees(np.arctan2(Rn[:,2,0],Rn[:,2,2])); pit=np.degrees(np.arcsin(Rn[:,2,1])); rol=np.degrees(np.arctan2(Rn[:,0,1],Rn[:,1,1])); mh,mv=np.degrees(np.arctan(W/2/f)),np.degrees(np.arctan(H/2/f))
print("guiñada",yaw.min().round(1),yaw.max().round(1),"cabeceo p5-50-95",np.percentile(pit,[5,50,95]).round(1),"alabeo",np.percentile(rol,[5,50,95]).round(2),"focal",np.percentile(f,[5,50,95]).round())
a0,a1=np.radians((yaw-mh).min()-1),np.radians((yaw+mh).max()+1); a0,a1=max(a0,-np.pi*.97),min(a1,np.pi*.97); fp=min(np.median(f),3600/(a1-a0)); PW=int((a1-a0)*fp); e0,e1=np.percentile(pit-mv,2)-1,min(62,np.percentile(pit+mv,98)+1); v0,v1=int(np.tan(np.radians(e0))*fp),int(np.tan(np.radians(e1))*fp); PH=v1-v0
det=pd.read_csv(f"{D}output/{ID}/detections.csv"); gr=dict(list(det.groupby("frame"))); cap=cv2.VideoCapture(f"{D}uploads/{ID}.mp4"); esc=W/cap.get(3); N=150
# reparto por guiñada y no por tiempo: así los extremos, que se ven poco, también tienen fotogramas
o=np.argsort(yaw); sel=set(np.linspace(0,len(fr)-1,N//2).astype(int)); bins=np.linspace(yaw.min(),yaw.max()+1e-6,26); rng=np.random.default_rng(0)
for a,b in zip(bins[:-1],bins[1:]): z=np.flatnonzero((yaw>=a)&(yaw<b)); sel|=set(rng.choice(z,min(len(z),3),replace=False)) if len(z) else set()
sel=np.array(sorted(sel)); I=[];M=[]
for i in sel:
    cap.set(1,int(fr[i])); ok,im=cap.read(); im=cv2.resize(im,(W,H),interpolation=cv2.INTER_AREA); m=np.ones((H,W),np.uint8)
    for x1,y1,x2,y2 in gr.get(fr[i],pd.DataFrame(columns=["x1","y1","x2","y2"]))[["x1","y1","x2","y2"]].to_numpy()*esc: m[max(0,int(y1-4)):int(y2+6),max(0,int(x1-4)):int(x2+4)]=0
    m[int(.88*H):,int(.86*W):]=0; m[:3]=m[-3:]=0; m[:,:3]=m[:,-3:]=0; I.append(im); M.append(m)
out=np.zeros((PH,PW,3),np.uint8); cuenta=np.zeros((PH,PW),np.uint8); el=(v0+np.arange(PH)+.5)/fp; PASO=160
for x0 in range(0,PW,PASO):
    az=a0+(np.arange(x0,min(PW,x0+PASO))+.5)/fp; AZ,EL=np.meshgrid(az,el); ray=np.stack([np.sin(AZ),EL,np.cos(AZ)],-1).reshape(-1,3); S=[]
    for q,i in enumerate(sel):
        if np.abs(np.angle(np.exp(1j*(az.mean()-np.radians(yaw[i])))))>np.radians(mh[i]+6)+PASO/2/fp: continue
        c=ray@Rn[i].T; z=c[:,2]; u=c[:,:2]/np.where(z>.05,z,np.nan)[:,None]*f[i]; u[(np.abs(u)>2*W).any(1)]=np.nan; p=inverso(np.nan_to_num(u,nan=1e5),k1,W); p[~np.isfinite(u).all(1)]=np.nan
        mx=np.nan_to_num(p[:,0]+W/2,nan=-9).astype(np.float32).reshape(AZ.shape); my=np.nan_to_num(p[:,1]+H/2,nan=-9).astype(np.float32).reshape(AZ.shape); a=cv2.remap(I[q],mx,my,cv2.INTER_LINEAR,borderValue=0).astype(np.float32); a[cv2.remap(M[q],mx,my,cv2.INTER_NEAREST,borderValue=0)==0]=np.nan; S.append(a)
    if S: S=np.stack(S); out[:,x0:x0+PASO]=np.nan_to_num(np.nanmedian(S,0)).astype(np.uint8)
cv2.imwrite(f"pano_{V}.jpg",out,[1,93]); np.savez(f"nivel_{V}.npz",B=B,a0=a0,v0=v0,fp=fp,PW=PW,PH=PH); print(PW,PH,"fotogramas",len(sel))
