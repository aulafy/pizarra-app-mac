"""Experimental, planos centrales confirmados. Ajuste afín local de la elipse."""
import cv2
import numpy as np
from scipy.optimize import differential_evolution
from .midline import align_midline


def ellipse_basis(points):
    """Centro, semiejes y pendiente del diámetro conjugado al eje vertical."""
    (cx,cy),(d1,d2),angle = cv2.fitEllipse(points.astype(np.float32))
    c,s = np.cos(np.radians(angle)),np.sin(np.radians(angle))
    R = np.array([[c,-s],[s,c]])
    cov = R @ np.diag([d1*d1/4,d2*d2/4]) @ R.T
    return cx,cy,np.sqrt(cov[0,0]),np.sqrt(np.linalg.det(cov)/cov[0,0]),cov[1,0]/cov[0,0]


def fit_arc(image, stripe, H, length, width, radius):
    h,w = image.shape[:2]
    base = align_midline(stripe,H,length,(w,h))
    if base is None:
        return None
    scale = 960/w
    slope = (stripe[1,0]-stripe[0,0])/(stripe[1,1]-stripe[0,1])
    intercept = stripe[0,0]-slope*stripe[0,1]
    # En coordenadas locales la raya pintada coincide con x=0.
    local = np.array([[scale,-slope*scale,-intercept*scale],[0,scale,0],[0,0,1]])
    theta = np.linspace(0,2*np.pi,160,endpoint=False)
    u,v = np.cos(theta),np.sin(theta)
    world = np.array([length/2+radius*u,width/2+radius*v,np.ones_like(u)])
    q = local @ np.linalg.inv(base) @ world
    if np.min(q[2])*np.max(q[2]) <= 0:
        return None
    x0,y0,a,b,m = ellipse_basis((q[:2]/q[2]).T)
    if not (45 < a < 430 and 7 < b < 130):
        return None
    frame = cv2.resize(image,(960,round(h*scale)),interpolation=cv2.INTER_AREA)
    gray = frame.min(axis=2).astype(np.float32)
    ridge = cv2.GaussianBlur(gray,(3,3),.65)-cv2.GaussianBlur(gray,(15,15),3)
    response = cv2.GaussianBlur(np.clip((ridge-2)/12,0,1),(5,5),.95)

    # Descartar grada y bordes de jugadores con contraste muy alto.
    smooth = cv2.blur(frame,(9,9)).astype(float)
    ref = np.median(smooth[frame.shape[0]//2::6,::6],axis=(0,1))
    grass = np.max(abs(smooth-ref),axis=2)<35
    # Primera fila del bloque de césped continuo más cercano al observador.
    clutter = cv2.blur((np.abs(ridge)>12).astype('f'),(31,13))
    bad = np.where(((clutter>.055) | ~grass).mean(axis=1)[:frame.shape[0]//2]>.34)[0]
    if len(bad) and len(bad) > frame.shape[0]*.05:
        response[:bad[-1]+8] = 0
    # Una raya brillante y estrecha también genera contraste alto.
    thin = cv2.morphologyEx((ridge>12).astype('uint8'),cv2.MORPH_OPEN,np.ones((6,6),'uint8'))
    response[(clutter>.09) & (cv2.dilate(thin,np.ones((13,13),'uint8'))>0)] = 0
    grass = cv2.morphologyEx(grass.astype('uint8'),cv2.MORPH_CLOSE,np.ones((11,11),'uint8'))
    response *= cv2.erode(grass.astype('f'),np.ones((11,11),'uint8'))

    def loss(params):
        y,r,t,k = np.atleast_2d(params).reshape(4,-1,1)
        dx = r*u
        # La perspectiva puede desplazar el centro de la elipse.
        X = dx+x0*r/a
        Y = y+t*v+k*dx
        xx = X+slope*Y+intercept*scale
        visible = (xx>2)&(xx<957)&(Y>frame.shape[0]*.15)&(Y<frame.shape[0]-3)&(abs(X)>12)
        intensity = cv2.remap(response,xx.astype('f'),Y.astype('f'),cv2.INTER_LINEAR)
        scores = (intensity*visible).reshape(-1,8,20).mean(axis=2)
        return -np.minimum(scores,.23).mean(axis=1)

    bounds = [(max(100,y0-115),min(frame.shape[0]*.72,y0+55)),
              (a*.72,a*1.52),(b*.4,b*1.32),(m-.09,m+.09)]
    if bounds[0][0] >= bounds[0][1]:
        return None
    res = differential_evolution(loss,bounds,vectorized=True,updating='deferred',
                                 seed=12,maxiter=65,popsize=22,polish=False)
    y,r,t,k = res.x
    if -res.fun < .04:
        return None
    # Inversa del cambio afín. La recta x=0 queda fija como conjunto.
    shear = m*a/r - b*k/t
    translate = y0-b*y/t-shear*x0*r/a
    transform = np.array([[a/r,0,0],[shear,b/t,translate],[0,0,1]])
    return base @ np.linalg.inv(local) @ transform @ local


def physical_arc(H, size, length, width, radius):
    """Preserva la elipse y la raya. Supone cámara nivelada, píxel cuadrado y centro óptico central."""
    from scipy.optimize import least_squares
    if H is None:
        return None
    w, h = size
    # Cambios proyectivos del círculo unidad que conservan el diámetro x=0.
    # El parámetro t desplaza el centro a lo largo de ese diámetro.
    field = np.array([[radius,0,length/2],[0,radius,width/2],[0,0,1.]])
    center = np.array([[1.,0,-w/2],[0,1,-h/2],[0,0,1.]])
    P = center @ np.linalg.inv(H) @ field
    P /= P[2,2]

    def boost(t):
        return np.array([[np.sqrt(1-t*t),0,0],[0,1,t],[0,t,1]])

    def residual(params):
        t,f = params
        A = np.diag([1.,1.,f*w]) @ P @ boost(t)
        x,y = A[:,0], A[:,1]
        normal = np.cross(x,y)
        return [x@y/(np.linalg.norm(x)*np.linalg.norm(y)),
                np.log(np.linalg.norm(x)/np.linalg.norm(y)),
                normal[0]/np.linalg.norm(normal)]

    result = least_squares(residual,[0.,1.],bounds=([-.7,.35],[.7,5.]))
    if np.linalg.norm(result.fun) > .12:
        return None
    B = np.linalg.inv(center) @ P @ boost(result.x[0]) @ np.linalg.inv(field)
    corners = np.array([[0,0,1],[length,0,1],[0,width,1],[length,width,1]])
    depths = corners @ B[2]
    if depths.min() < .15 or depths.max()/depths.min() > 8:
        return None
    return np.linalg.inv(B)


def supported_field(image, H, length, width, radius):
    """Descarta candidatos sin arcos repartidos o que envían el césped fuera del campo."""
    from .refine import pitch_mask
    if H is None:
        return False
    h,w = image.shape[:2]
    frame = cv2.resize(image,(960,540),interpolation=cv2.INTER_AREA)
    grass = pitch_mask(frame)
    y,x = np.mgrid[100:530:10,10:950:10]
    sample = grass[y,x] > 0
    if sample.sum() < 500:
        return False
    pixels = np.array([x[sample]*w/960,y[sample]*h/540,np.ones(sample.sum())])
    field = H @ pixels
    if np.min(field[2])*np.max(field[2]) <= 0:
        return False
    X,Y = field[:2]/field[2]
    inside = (X>=-4)&(X<=length+4)&(Y>=-4)&(Y<=width+4)
    if inside.mean() < .90:
        return False
    angle = np.linspace(0,2*np.pi,360,endpoint=False)
    circle = np.array([length/2+radius*np.cos(angle),width/2+radius*np.sin(angle),np.ones_like(angle)])
    q = np.linalg.inv(H) @ circle
    if np.min(q[2])*np.max(q[2]) <= 0:
        return False
    u,v = q[:2]/q[2]*np.array([[960/w],[540/h]])
    gray = frame.min(axis=2).astype(np.float32)
    ridge = gray - cv2.GaussianBlur(gray,(15,15),3)
    peak = cv2.dilate(ridge,np.ones((5,5),np.uint8))
    hits = cv2.remap(peak,u.astype('f'),v.astype('f'),cv2.INTER_LINEAR).reshape(8,-1)>10
    return bool((hits.mean(axis=1)>.38).sum()>=6)
