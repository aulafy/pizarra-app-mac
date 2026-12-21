"""Dibuja el campo sobre un fotograma real. uso: ver.py ID V fotograma salida [x y w h escala]"""
import sys,numpy as np,cv2
sys.argv_=sys.argv; from posar import Camara; from lente import *
from scipy.spatial.transform import Rotation as Rot
ID,V,f,out=sys.argv[1],sys.argv[2],int(sys.argv[3]),sys.argv[4]
def a_imagen(c,p,R,fo,ancho):
    Cx,Cy,h,yaw,t1,t2,L,W,e,bo=c.q; d=np.c_[p[:,0]-Cx,np.full(len(p),h),p[:,1]-Cy]@Rot.from_euler("y",yaw).as_matrix().T@Rot.from_rotvec([t1,0,t2]).as_matrix().T
    az=np.arctan2(d[:,0],d[:,2])*e; t=d[:,1]/np.hypot(d[:,0],d[:,2])*e; v=np.c_[np.sin(az),t,np.cos(az)]@R.T; z=v[:,2]; u=inverso(v[:,:2]/np.maximum(z,.05)[:,None]*fo,c.k1,c.W); u[(z<.1)|(np.abs(u)>2000).any(1)]=np.nan; return (u+[c.W/2,c.H/2])*ancho/c.W
def lineas_campo(ID,L,W):
    import json; sys.path.insert(0,"~/claude/ma-integrar"); from analytics.profile import from_profile
    P=from_profile(next(x for x in json.load(open("~/claude/match-analytics/web/data/matches.json")) if x["id"]==ID).get("profile")); my=W/2; S=[((0,0),(L,0)),((0,W),(L,W)),((0,0),(0,W)),((L,0),(L,W)),((L/2,0),(L/2,W))]
    for x,q in ((0,1),(L,-1)):
        for dp,wd in ((P.box_depth,P.box_width),(P.goal_area_depth,P.goal_area_width)):
            if dp>0: S+=[((x,my-wd/2),(x+q*dp,my-wd/2)),((x+q*dp,my-wd/2),(x+q*dp,my+wd/2)),((x+q*dp,my+wd/2),(x,my+wd/2))]
    o=[np.array(a,float)+(np.array(b,float)-a)*np.linspace(0,1,400)[:,None] for a,b in S]; t=np.linspace(0,2*np.pi,300); R=P.centre_radius; o.append(np.c_[L/2+R*np.cos(t),my+R*np.sin(t)]); u=P.box_depth-P.penalty_spot
    if 0<u<R: t=np.linspace(-1,1,80)*np.arccos(u/R); o+=[np.c_[P.penalty_spot+R*np.cos(t),my+R*np.sin(t)],np.c_[L-P.penalty_spot-R*np.cos(t),my+R*np.sin(t)]]
    return o
if __name__=="__main__":
    c=Camara(ID,V); c.cap.set(1,f); ok,im=c.cap.read(); w=im.shape[1]; R,fo=c.postura(f)
    for l in lineas_campo(ID,c.q[6],c.q[7]):
        u=a_imagen(c,l,R,fo,w)
        for a,b in zip(u[:-1],u[1:]):
            if np.isfinite(a).all() and np.isfinite(b).all() and np.abs(a).max()<4000: cv2.line(im,tuple(int(z*16) for z in a),tuple(int(z*16) for z in b),(40,40,255),1 if w>1200 else 1,cv2.LINE_AA,4)
    if len(sys.argv)>5: x,y,a,b,s=map(int,sys.argv[5:10]); im=cv2.resize(im[y:y+b,x:x+a],None,fx=s,fy=s,interpolation=cv2.INTER_CUBIC)
    cv2.imwrite(out,im)
