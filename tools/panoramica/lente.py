import numpy as np
def mapa(p,k,W):                                           # píxel centrado -> plano ideal
    p=(p-np.array([k[2],k[3]])*100)*np.array([1,1+k[4]]); p=p+np.c_[k[5]*p[:,1],0*p[:,1]]; r2=(p**2).sum(1)/(W/2)**2; return p*(1+k[0]*r2+k[1]*r2*r2)[:,None]
def inverso(u,k,W):                                        # plano ideal -> píxel centrado
    p=u.copy()
    for _ in range(8): r2=np.minimum((p**2).sum(1)/(W/2)**2,4); p=u/(1+k[0]*r2+k[1]*r2*r2)[:,None]
    p=p-np.c_[k[5]*p[:,1],0*p[:,1]]; return p/np.array([1,1+k[4]])+np.array([k[2],k[3]])*100
