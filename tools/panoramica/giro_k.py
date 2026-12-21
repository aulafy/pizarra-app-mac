"""Paso 2: giro y focal de cada fotograma, todos a la vez. uso: giro.py XXXX [f_ini]"""
import sys,numpy as np,time,heapq
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix
from scipy.spatial.transform import Rotation as Rot
X=sys.argv[1]; d=np.load(f"pares_{X}.npy",allow_pickle=True)[0]; P,W,H,fr=d["P"],d["W"],d["H"],d["fr"]; N=len(fr); c=np.array([W/2,H/2]); t0=time.time()
C=np.array([[1,0,c[0]],[0,1,c[1]],[0,0,1.]]); Ci=np.linalg.inv(C)
def focales(G):                                            # Szeliski: dos estimaciones de f_i y f_j con G centrada
    h=(Ci@G@C).ravel(); h=h/h[8]; o=[None,None]
    d1,d2=h[6]*h[7],(h[7]-h[6])*(h[7]+h[6]); v1=-(h[0]*h[1]+h[3]*h[4])/d1 if d1 else -1; v2=(h[0]**2+h[3]**2-h[1]**2-h[4]**2)/d2 if d2 else -1
    if v1<v2: v1,v2=v2,v1; d1,d2=d2,d1
    if v1>0 and v2>0: o[0]=np.sqrt(v1 if abs(d1)>abs(d2) else v2)
    elif v1>0: o[0]=np.sqrt(v1)
    return o[0]
fs=[]
for (i,j),(G,a,b,n) in P.items():
    if n>80:
        F=focales(G); 
        if F and 300<F<20000: fs.append(F)
f0=float(sys.argv[2]) if len(sys.argv)>2 else np.median(fs); print("focal inicial",round(f0),"de",len(fs),"; p25-p75",np.percentile(fs,[25,75]).round())
grafo={i:[] for i in range(N)}
for (i,j),(G,a,b,n) in P.items(): grafo[i].append((j,G,n)); grafo[j].append((i,np.linalg.inv(G),n))
ref=max(range(N),key=lambda i:sum(x[2] for x in grafo[i])); R=[None]*N; f=np.full(N,f0); R[ref]=np.eye(3); cola=[(-n,ref,j,id(G),G) for j,G,n in grafo[ref]]; heapq.heapify(cola)
while cola:                                                # árbol de las parejas más seguras
    _,i,j,_,G=heapq.heappop(cola)
    if R[j] is not None: continue
    M=Ci@G@C@np.diag([f[i],f[i],1]); M/=np.cbrt(np.linalg.det(M)); 
    a=np.linalg.norm(M[:2],axis=1).mean()/np.linalg.norm(M[2]); f[j]=np.clip(a,f0/3,f0*4); Q=np.diag([1/f[j],1/f[j],1])@M; U,_,Vt=np.linalg.svd(Q); Q=U@Vt; Q*=np.sign(np.linalg.det(Q)); R[j]=Q@R[i]
    for k,G2,n in grafo[j]:
        if R[k] is None: heapq.heappush(cola,(-n,j,k,id(G2),G2))
bien=np.array([r is not None for r in R]); print("conectados",bien.sum(),"de",N)
idx=np.cumsum(bien)-1; n=bien.sum(); I=[];J=[];A=[];B=[]
for (i,j),(G,a,b,_) in P.items():
    if bien[i] and bien[j]: I+=[idx[i]]*len(a); J+=[idx[j]]*len(a); A.append(a); B.append(b)
I,J=np.array(I),np.array(J); A,B=np.concatenate(A)-c,np.concatenate(B)-c; rv=Rot.from_matrix(np.array([r for r in R if r is not None])).as_rotvec(); lf=np.log(f[bien])
def rayo(p,f,k):
    p=(p-np.array([k[2],k[3]])*100)*np.array([1,1+k[4]]); p=p+np.c_[k[5]*p[:,1],0*p[:,1]]; r2=(p**2).sum(1)/(W/2)**2; u=p*(1+k[0]*r2+k[1]*r2*r2)[:,None]; v=np.c_[u/f[:,None],np.ones(len(p))]; return v/np.linalg.norm(v,axis=1,keepdims=True)
def res(x,full=False):
    rv,lf,k1=x[:3*n].reshape(n,3),x[3*n:4*n],x[-1]; Rm=Rot.from_rotvec(rv).as_matrix(); f=np.exp(lf)
    va=np.einsum("nji,nj->ni",Rm[I],rayo(A,f[I],k1)); vb=np.einsum("nji,nj->ni",Rm[J],rayo(B,f[J],k1))   # rayos en la referencia
    e=(va-vb)*np.sqrt(f[I]*f[J])[:,None]                                                                      # ≈ píxeles
    return np.linalg.norm(e,axis=1) if full else np.r_[e.ravel(), 1e-3*(lf-np.log(f0))*W]
m=len(I)
def mapa(p,k):                                             # píxel -> plano ideal (sin dividir por f)
    p=(p-np.array([k[2],k[3]])*100)*np.array([1,1+k[4]]); p=p+np.c_[k[5]*p[:,1],0*p[:,1]]; r2=(p**2).sum(1)/(W/2)**2; return p*(1+k[0]*r2+k[1]*r2*r2)[:,None]
def inverso(u,k):                                          # plano ideal -> píxel
    p=u.copy()
    for _ in range(8): r2=np.minimum((p**2).sum(1)/(W/2)**2,4); p=u/(1+k[0]*r2+k[1]*r2*r2)[:,None]
    p=p-np.c_[k[5]*p[:,1],0*p[:,1]]; return p/np.array([1,1+k[4]])+np.array([k[2],k[3]])*100
def obs(rvi,lfi,rvj,lfj,k1):
    fi,fj=np.exp(lfi),np.exp(lfj); v=np.c_[mapa(A,k1)/fi[:,None],np.ones(m)]; v=np.einsum("nji,nj->ni",Rot.from_rotvec(rvi).as_matrix(),v); v=np.einsum("nij,nj->ni",Rot.from_rotvec(rvj).as_matrix(),v)
    return inverso(v[:,:2]/np.maximum(v[:,2:],.05)*fj[:,None],k1)-B
def lin(rv,lf,k1):
    base=[rv[I],lf[I],rv[J],lf[J],k1]; r=obs(*base); D=np.zeros((m,2,14)); h=1e-6
    for q in range(14):
        b=[np.array(z,copy=True) if not np.isscalar(z) else z for z in base]
        if q<3: b[0][:,q]+=h
        elif q==3: b[1]=b[1]+h
        elif q<7: b[2][:,q-4]+=h
        elif q==7: b[3]=b[3]+h
        else: b[4]=np.array(k1,float); b[4][q-8]+=h
        D[:,:,q]=(obs(*b)-r)/h
    return r,D
def coste(r): e2=(r**2).sum(1)/S2; return (S2*2*(np.sqrt(1+e2)-1)).sum()

LIB=np.array([c in sys.argv[3] for c in 'abxyrc']); S2=1.5**2; rv=rv.copy(); lf=lf.copy(); k1=np.zeros(6); mu=1e-3; NP=4*n+6; cols=np.c_[4*I,4*I+1,4*I+2,4*I+3,4*J,4*J+1,4*J+2,4*J+3,np.full(m,4*n),np.full(m,4*n+1),np.full(m,4*n+2),np.full(m,4*n+3),np.full(m,4*n+4),np.full(m,4*n+5)]
if len(sys.argv)>4:
    g=np.load(sys.argv[4]); rv=g['rv'].copy(); lf=np.log(g['f']); k1=np.zeros(6); kk=np.atleast_1d(g['k1']); k1[:len(kk)]=kk; f0=1
par_=I.astype(np.int64)*100000+J; _,pin=np.unique(par_,return_inverse=True)
def limpia(lim):
    global A,B,I,J,m,cols,pin
    e=np.linalg.norm(obs(rv[I],lf[I],rv[J],lf[J],k1),axis=1); o=np.argsort(pin,kind="stable"); cor=np.searchsorted(pin[o],np.arange(pin.max()+2)); med=np.array([np.median(e[o[cor[t]:cor[t+1]]]) if cor[t+1]>cor[t] else 1e9 for t in range(pin.max()+1)])
    ok=(med[pin]<lim)&(e<4*lim); print("   limpieza a",lim,"px: fuera",(med>=lim).sum(),"parejas y",(~ok).sum(),"puntos",flush=True); A,B,I,J,pin=A[ok],B[ok],I[ok],J[ok],pin[ok]; cols=cols[ok]; m=len(I)
limpia(5.); r,D=lin(rv,lf,k1); c0=coste(r); cini=c0
for it in range(60):
    w=1/np.sqrt(1+(r**2).sum(1)/S2); JJ=np.einsum("n,nka,nkb->nab",w,D,D); g=np.einsum("n,nka,nk->na",w,D,r); M=np.zeros((NP,NP)); G=np.zeros(NP)
    np.add.at(M,(cols[:,:,None],cols[:,None,:]),JJ); np.add.at(G,cols,g)
    M[range(3),range(3)]+=1e9                              # la primera fija el giro de referencia
    pk=4*n+np.arange(6); lib=LIB; PS=np.where(lib,[.3,.3,.3,.3,.3,.1],1e-7); M[pk,pk]+=1/PS**2; G[pk]+=k1/PS**2; M[np.arange(n)*4+3,np.arange(n)*4+3]+=1e-6
    while True:
        dx=np.linalg.solve(M+mu*np.diag(np.diag(M))+1e-4*np.eye(NP),-G); rv2=rv+dx[:-6].reshape(n,4)[:,:3]; lf2=lf+dx[:-6].reshape(n,4)[:,3]; k2=k1+dx[-6:]; r2=obs(rv2[I],lf2[I],rv2[J],lf2[J],k2); c1=coste(r2)
        if c1<c0: break
        mu*=8
        if mu>1e6: break
    if mu>1e6: break
    fin=(c0-c1)/c0<1e-6; rv,lf,k1,c0=rv2,lf2,k2,c1; mu=max(mu/6,1e-9); r,D=lin(rv,lf,k1)
    if fin: break
e=np.linalg.norm(r,axis=1); F=np.exp(lf); Rm=Rot.from_rotvec(rv).as_matrix(); ax=Rm[:,2]
print("iteraciones",it+1,"coste inicial",round(cini),"final",round(c0),"error final: mediana %.2f px, p90 %.2f px"%(np.median(e),np.percentile(e,90)),"k1 k2 cx cy asp ciz",(k1*[1,1,100,100,1,1]).round(4),round(time.time()-t0),"s")
print("focal p5-p50-p95",np.percentile(F,[5,50,95]).round(),"ángulo horizontal",np.degrees(2*np.arctan(W/2/np.percentile(F,[95,50,5]))).round(1),"giro máx",np.degrees(np.arccos(np.clip((ax@ax.T).min(),-1,1))).round(1))
np.savez(f"giro_{X}_{sys.argv[3]}.npz",frames=fr[bien],rv=rv,f=F,k1=k1,W=W,H=H,fps=d["fps"],err=e,I=I,J=J)
