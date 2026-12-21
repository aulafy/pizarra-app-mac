"""Encajar el campo (11, 8, 7, sala) en la panorámica del vídeo entero. uso: encaje.py ID V  → campo_V.npz, encaje_V.jpg
Coordenadas: x a lo largo, y=0 la banda de la cámara. q = [Cx, Cy, h, yaw, t1, t2, L, W, escala, bombeo]"""
import sys,json,time,numpy as np,cv2
sys.path.insert(0,"~/claude/ma-integrar")
from analytics.profile import from_profile
from scipy.ndimage import distance_transform_edt, map_coordinates
from scipy.spatial import cKDTree
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot
D="~/claude/match-analytics/"; ID,V=sys.argv[1:3]; t0=time.time(); BOMBEO="--bombeo" in sys.argv; VER="-v" in sys.argv
P=from_profile(next(x for x in json.load(open(D+"web/data/matches.json")) if x["id"]==ID).get("profile")); L0,W0=P.length,P.width; SC=L0/105
n=np.load(f"nivel_{V}.npz"); a0,v0,fp,PW,PH=float(n["a0"]),int(n["v0"]),float(n["fp"]),int(n["PW"]),int(n["PH"]); im=cv2.imread(f"pano_{V}.jpg")
# ---------- líneas que se ven
def adelgaza(m):
    a=np.pad(m.astype(np.uint8),1)
    while True:
        n0=a.sum()
        for paso in (0,1):
            Q=[np.roll(a,d,(0,1)) for d in ((1,0),(1,-1),(0,-1),(-1,-1),(-1,0),(-1,1),(0,1),(1,1))]; B=sum(p.astype(np.int16) for p in Q); T=sum(((Q[i]==0)&(Q[(i+1)%8]==1)).astype(np.int16) for i in range(8))
            c=(Q[0]*Q[2]*Q[4]==0)&(Q[2]*Q[4]*Q[6]==0) if paso==0 else (Q[0]*Q[2]*Q[6]==0)&(Q[0]*Q[4]*Q[6]==0); a[(a==1)&(B>=2)&(B<=6)&(T==1)&c]=0
        if a.sum()==n0: return a[1:-1,1:-1]>0
def lineas():
    hay=cv2.erode((im.sum(-1)>12).astype(np.uint8),np.ones((9,9)))>0; lab_=cv2.cvtColor(im,cv2.COLOR_BGR2LAB).astype(np.float32); hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV)
    verde=((hsv[...,0]>28)&(hsv[...,0]<95)&(hsv[...,1]>40)).astype(np.uint8); vd=cv2.blur(verde.astype(np.float32),(3,3))>.6
    ces=cv2.morphologyEx(cv2.morphologyEx(verde,cv2.MORPH_CLOSE,np.ones((15,15))),cv2.MORPH_OPEN,np.ones((25,25))); k,lab,st,_=cv2.connectedComponentsWithStats(ces); ces=cv2.dilate((lab==1+np.argmax(st[1:,4])).astype(np.uint8),np.ones((7,7)))>0
    g=cv2.GaussianBlur(lab_[...,0],(3,3),0); r=np.zeros_like(g)
    for w in (3,5,9):
        for dx,dy in ((0,w),(w,0),(int(.7*w)+1,int(.7*w)+1),(int(.7*w)+1,-int(.7*w)-1)):
            a=np.roll(g,(dy,dx),(0,1)); b=np.roll(g,(-dy,-dx),(0,1)); lado=np.roll(vd,(dy,dx),(0,1))&np.roll(vd,(-dy,-dx),(0,1)); r=np.maximum(r,np.where(lado,np.minimum(g-a,g-b),0))
    m=(r>7)&hay&ces; k,lab,st,_=cv2.connectedComponentsWithStats(m.astype(np.uint8),connectivity=8); esq=adelgaza(m); ne=np.bincount(lab[esq],minlength=k); lar=np.hypot(st[:,2],st[:,3])
    ok=((lar>=40)&(ne<=2.6*lar)&(st[:,4]/np.maximum(1,ne)<14))|(lar>=160); ok[0]=False; m=ok[lab]; esq&=m
    gs=cv2.GaussianBlur(m.astype(np.float32),(0,0),2.); gx,gy=cv2.Sobel(gs,cv2.CV_32F,1,0),cv2.Sobel(gs,cv2.CV_32F,0,1); Jx,Jy,Jc=(cv2.GaussianBlur(z,(0,0),4.) for z in (gx*gx,gy*gy,gx*gy)); ang=.5*np.arctan2(2*Jc,Jx-Jy)
    ly,lx=np.nonzero(esq); rng=np.random.default_rng(0); q=rng.permutation(len(lx)); LP=np.c_[lx,ly][q].astype(float); c=(LP//7).astype(int); _,u=np.unique(c[:,0]*10000+c[:,1],return_index=True); LP=LP[u]; a=ang[LP[:,1].astype(int),LP[:,0].astype(int)]
    return hay,ces,m,LP,np.c_[np.cos(a),np.sin(a)],a
hay,ces,m,LP,NL,ANG=lineas(); DT=distance_transform_edt(~m).astype(np.float32); cv2.imwrite(f"lineas_{V}.png",m.astype(np.uint8)*255); rng=np.random.default_rng(1); LB=LP[rng.choice(len(LP),min(350,len(LP)),replace=False)]
print("trozos de línea",len(LP),"panorámica",PW,"x",PH)
# ---------- el campo
def tramos(L,W):
    my=W/2; s=[("banda cerca",(0,0),(L,0)),("banda lejos",(0,W),(L,W)),("fondo izq",(0,0),(0,W)),("fondo der",(L,0),(L,W)),("medio",(L/2,0),(L/2,W))]
    for nom,x,q in (("izq",0,1),("der",L,-1)):
        for a,dp,wd in (("area",P.box_depth,P.box_width),("peq",P.goal_area_depth,P.goal_area_width)):
            if dp>0: s+=[(f"{nom} {a} cerca",(x,my-wd/2),(x+q*dp,my-wd/2)),(f"{nom} {a} frente",(x+q*dp,my-wd/2),(x+q*dp,my+wd/2)),(f"{nom} {a} lejos",(x+q*dp,my+wd/2),(x,my+wd/2))]
    return s
NOM=[t[0] for t in tramos(L0,W0)]+["arco izq","arco der","circulo"]
def cuentas(paso): return [max(3,int(np.hypot(b[0]-a[0],b[1]-a[1])/paso)) for _,a,b in tramos(L0,W0)]
def campo(L,W,C,paso):
    s=[a+(np.array(b,float)-a)*np.linspace(0,1,k)[:,None] for (_,a,b),k in zip([(x,np.array(y,float),z) for x,y,z in tramos(L,W)],C)]; R=P.centre_radius; u=P.box_depth-P.penalty_spot; k=max(8,int(3*R/paso))
    t=np.linspace(-1,1,k)*(np.arccos(u/R) if 0<u<R else 1e-3); my=W/2
    s+=[np.c_[P.penalty_spot+R*np.cos(t),my+R*np.sin(t)],np.c_[L-P.penalty_spot-R*np.cos(t),my+R*np.sin(t)]]; t=np.linspace(0,2*np.pi,2*k); s.append(np.c_[L/2+R*np.cos(t),my+R*np.sin(t)]); return s
PASO=.15*max(.6,SC); CF=cuentas(PASO); CG=cuentas(1.2*SC); SEG=np.repeat(np.arange(len(NOM)),[len(x) for x in campo(L0,W0,CF,PASO)])
def fino(q): return np.concatenate(campo(q[6],q[7],CF,PASO))
def proy(p,q):
    Cx,Cy,h,yaw,t1,t2=q[:6]; e=q[8] if len(q)>8 else 1.; z=q[9]*(1-((p[:,1]-q[7]/2)/(q[7]/2))**2) if len(q)>9 and q[9] else 0.
    d=np.c_[p[:,0]-Cx,np.zeros(len(p))+h-z,p[:,1]-Cy]@Rot.from_euler("y",yaw).as_matrix().T@Rot.from_rotvec([t1,0,t2]).as_matrix().T; ro=np.hypot(d[:,0],d[:,2])
    return np.c_[(np.arctan2(d[:,0],d[:,2])*e-a0)*fp,d[:,1]/ro*e*fp-v0]
def dentro(uv): return (uv[:,0]>2)&(uv[:,0]<PW-2)&(uv[:,1]>2)&(uv[:,1]<PH-2)
def visible(uv):
    x=np.clip(uv[:,0].astype(int),0,PW-1); y=np.clip(uv[:,1].astype(int),0,PH-1); return dentro(uv)&hay[y,x]&ces[y,x]
def dist(uv,lim=60.): return map_coordinates(DT,[uv[:,1]-.5,uv[:,0]-.5],order=1,mode="constant",cval=lim)
# ---------- búsqueda gruesa
T=np.concatenate(campo(L0,W0,CG,1.2*SC)); cand=[]; CX,YA=[z.ravel() for z in np.meshgrid(np.linspace(L0*.06,L0*.94,23),np.radians(np.arange(-51,52,3.)))]; cy_,sy_=np.cos(YA)[:,None],np.sin(YA)[:,None]; DTc=np.minimum(DT,60)
for h in (1.8,2.4,3.2,4.2,5.5,7,9,12,16,21):
    for Cy in (-1.5,-4,-7,-11,-16,-23,-32):
        dx=T[None,:,0]-CX[:,None]; dz=T[None,:,1]-Cy; X_=dx*cy_-dz*sy_; Z_=dx*sy_+dz*cy_; ro=np.hypot(X_,Z_); az=np.arctan2(X_,Z_); u=(az-a0)*fp; ui=np.clip(u,0,PW-1).astype(np.int32)
        for t1 in np.radians((-3.,0.,3.)):
            vv=(h/ro+t1*np.cos(az)*-1)*fp-v0; vi=np.clip(vv,0,PH-1).astype(np.int32); vis_=(u>2)&(u<PW-2)&(vv>2)&(vv<PH-2)&hay[vi,ui]&ces[vi,ui]; nv=vis_.sum(1); d1=(DTc[vi,ui]*vis_).sum(1)/np.maximum(1,nv)
            for k in np.flatnonzero((nv>.35*len(T))&(d1<45)): cand.append((d1[k]+10*(1-nv[k]/len(T)),CX[k],Cy,h,YA[k],t1))
cand.sort(); c2=[]
for c in cand[:15000]:
    uv=proy(T,(c[1],c[2],c[3],c[4],c[5],0)); v=visible(uv)
    if v.sum()>.3*len(T): c2.append((np.minimum(dist(uv[v]),60).mean()+np.minimum(cKDTree(uv[v]).query(LB)[0],60).mean()+10*(1-v.mean()),)+c[1:])
print("búsqueda",len(cand),len(c2),end=" "); cand=sorted(c2); print("mejor",np.round(cand[0],2) if cand else None,round(time.time()-t0),"s",flush=True)
BRAZO=.08; XS=[1,1,.3,.02,.01,.01,1,1,.01,.1]; INF=[-25,-70,1.2,-1.6,-.15,-.15,.8*L0,.7*W0,.93,-.6 if BOMBEO else -1e-6]; SUP=[L0+25,-.2,45,1.6,.15,.15,1.2*L0,1.4*W0,1.07,.6 if BOMBEO else 1e-6]
def previos(z): return np.r_[z[4]/.03,z[5]/.03,(z[6]-L0)/(4*SC),(z[7]-W0)/(4*SC),(z[8]-1)/.015,z[9]/.15]
def icp(q0,cortes=((45,12),(30,8),(22,5),(16,3),(14,3),(12,2.5)),vueltas=20):
    q=np.r_[q0[:6],L0,W0,1.,0.] if len(q0)==6 else np.array(q0,float); q=np.clip(q,np.array(INF)+1e-9,np.array(SUP)-1e-9)
    for c,fs in cortes:
        for _ in range(vueltas):
            uv=proy(fino(q),q); t=np.gradient(uv,axis=0); t/=np.linalg.norm(t,axis=1,keepdims=True)+1e-9; idx=np.flatnonzero(dentro(uv))
            if len(idx)<50: return None
            dd,ii=cKDTree(uv[idx]).query(LP,k=24,distance_upper_bound=c); ok=np.isfinite(dd); g=idx[np.where(ok,ii,0)]; bueno=ok&(np.abs(np.einsum("nkj,nj->nk",t[g],NL))<.3); s_=bueno.any(1); gi=g[np.arange(len(LP)),bueno.argmax(1)][s_]; P_,N_=LP[s_],NL[s_]
            if s_.sum()<40: return None
            gr=SEG[gi]*1000+np.round(np.mod(ANG[s_],np.pi)/np.radians(20)).astype(int)%9*20+(P_[:,0]//700).astype(int); _,inv,cn=np.unique(gr,return_inverse=True,return_counts=True); w=np.sqrt(np.minimum(cn,15)/cn)[inv]; pl=fino(q)[gi]; dis=np.sqrt((pl[:,0]-q[0])**2+(pl[:,1]-q[1])**2+q[2]**2); w=w/np.sqrt(1+(BRAZO*fp/dis)**2)
            f=lambda z:np.r_[w*((proy(fino(z)[gi],z)-P_)*N_).sum(1),previos(z)]
            s2=least_squares(f,q,x_scale=XS,loss="soft_l1",f_scale=fs,max_nfev=30,bounds=(INF,SUP)); dq=np.abs(s2.x-q).max(); q=s2.x
            if dq<2e-3: break
    return q
def nota(q):
    """Cuánto de lo que se ve queda explicado y cuánto de lo previsto se ve, por metros de línea y sin contar lo tapado."""
    uv=proy(fino(q),q); v=visible(uv); t=np.gradient(uv,axis=0); t/=np.linalg.norm(t,axis=1,keepdims=True)+1e-9; idx=np.flatnonzero(dentro(uv)); pl=fino(q); dis=np.sqrt((pl[:,0]-q[0])**2+(pl[:,1]-q[1])**2+q[2]**2); tol=3+BRAZO*fp/dis
    dd,ii=cKDTree(uv[idx]).query(LP,k=24,distance_upper_bound=20); ok=np.isfinite(dd); g=idx[np.where(ok,ii,0)]; b=(ok&(np.abs(np.einsum("nkj,nj->nk",t[g],NL))<.3)&(dd<tol[g])).any(1); atras=b.mean()
    an=np.r_[0,np.linalg.norm(np.diff(uv,axis=0),axis=1)]; an=np.minimum(an,20); sv=v&(SEG!=NOM.index("banda lejos")); si=dist(uv)<tol; delante=(an*sv*si).sum()/max(1,(an*sv).sum()); pot=np.array([ (an*sv*si)[SEG==k].sum()/max(1,(an*sv)[SEG==k].sum()) if (an*sv)[SEG==k].sum()>60 else np.nan for k in range(len(NOM))])
    return atras,delante,pot
fin=[];vis=set()
for c in cand[:6000]:
    key=(round(c[1]/(8*SC)),round(c[2]/5),round(np.log(c[3])*3),round(c[4]/.12),round(c[5]/.05))
    if key in vis: continue
    vis.add(key); q=icp([c[1],c[2],c[3],c[4],c[5],0],((45,12),(25,6)),6)
    if q is None: continue
    a,d,_=nota(q); pr=previos(q); fin.append((a+d-.02*min(20,(pr**2).sum()),tuple(q)))
    if len(fin)>=40: break
fin.sort(key=lambda z:-z[0]); sal=[]
for x in fin[:6]:
    q=icp(x[1]); 
    if q is None: continue
    a,d,pot=nota(q); pr=previos(q); sal.append((a+d-.02*min(20,(pr**2).sum()),a,d,q,pot)); print("   nota %.2f: visto explicado %.0f %%, previsto encontrado %.0f %%, campo %.1f x %.1f, altura %.2f, y %.1f"%(sal[-1][0],100*a,100*d,q[6],q[7],q[2],q[1]),flush=True)
sal.sort(key=lambda z:-z[0]); s,a,d,q,pot=sal[0]
print("cámara x %.1f y %.1f altura %.2f m | guiñada %.1f° inclinaciones %.2f° %.2f° | campo %.1f x %.1f m | escala %.4f bombeo %.2f"%(q[0],q[1],q[2],*np.degrees(q[3:6]),q[6],q[7],q[8],q[9])); print("NOTA %.2f (%.0f %% / %.0f %%)"%(s,100*a,100*d),"| líneas encontradas:",", ".join("%s %.0f"%(NOM[k],100*pot[k]) for k in range(len(NOM)) if np.isfinite(pot[k])),"|",round(time.time()-t0),"s")
o=im.copy(); uv=proy(fino(q),q); v=visible(uv)
for (x,y),z in zip(uv,v):
    if 0<=x<PW and 0<=y<PH: cv2.circle(o,(int(x),int(y)),1,(60,60,255) if z else (255,140,0),-1)
cv2.imwrite(f"encaje_{V}.jpg",o); np.savez(f"campo_{V}.npz",q=q,nota=s,atras=a,delante=d)
