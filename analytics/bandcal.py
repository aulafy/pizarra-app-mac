"""C05. Cámara desde círculo, diámetro central y una banda distante en plano central."""
import cv2
import numpy as np


def far_band(frame):
    """Candidato de banda en 960x540, con césped debajo y contraste transversal."""
    gray = frame.min(axis=2).astype('f')
    mask = gray - np.maximum(np.roll(gray,4,0),np.roll(gray,-4,0)) > 12
    mask[:45] = False
    mask[230:] = False
    lines = cv2.HoughLinesP(mask.astype('uint8'),1,np.pi/720,65,minLineLength=175,maxLineGap=20)
    if lines is None:
        return None
    grass = cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)
    green = (grass[:,:,0] >= 22)&(grass[:,:,0]<90)&(grass[:,:,1]>30)
    choices = []
    x = np.arange(960)
    for x1,y1,x2,y2 in lines.reshape(-1,4):
        if abs(x2-x1)<170 or abs(y2-y1)>.14*abs(x2-x1):
            continue
        m = (y2-y1)/(x2-x1)
        b = y1-m*x1
        y = np.rint(m*x+b).astype(int).clip(5,400)
        support = np.any(mask[y[:,None]+np.arange(-1,2),x[:,None]],axis=1)
        if support.mean()<.35 or green[y+10,x].mean()<.72:
            continue
        choices.append((support.mean()+.35*green[y-5,x].mean()+.002*y.mean(),m,b))
    return max(choices)[1:] if choices else None


def circle_pixels(frame, stripe, band):
    g = frame.min(axis=2).astype('f')
    # Crestas finas en cualquiera de las dos direcciones.
    ridges = np.maximum.reduce([g-np.maximum(np.roll(g,3,k),np.roll(g,-3,k)) for k in (0,1)])
    y,x = np.where(ridges > 16)
    slope,offset = stripe
    dx = x-slope*y-offset
    above = y-band[0]*x-band[1]
    sel = (abs(dx)>9)&(abs(dx)<340)&(above>20)&(above<305)&(y<460)&(x>5)&(x<955)
    return np.column_stack((dx[sel],y[sel])).astype('f')


def find_ellipse(points):
    """Consenso por sectores. No dar más peso a un jugador por tener más píxeles."""
    if len(points)<100:
        return None
    from .arcfit import ellipse_basis
    rng = np.random.default_rng(42)
    best = None
    x,y = points.T
    weights = np.zeros(540)
    counts = np.bincount(y.astype(int),minlength=540)
    weights[:] = 1/np.maximum(counts,1)**.5
    p = weights[y.astype(int)]
    samples = rng.choice(len(points),(500,5),p=p/p.sum())
    for i in range(len(samples)+3):
        if i<len(samples):
            sample = points[samples[i]]
        elif best is not None:
            sample = points[best[1]]
        else:
            break
        if len(sample)<5:
            continue
        try:
            el = cv2.fitEllipse(sample)
            if not all(15<d<760 for d in el[1]):
                continue
            cx,cy,a,b,k = ellipse_basis(sample)
        except (cv2.error,ValueError):
            continue
        if not (65<a<355 and 12<b<135 and b<a*.78 and abs(cx)<.43*a and abs(k)<.32):
            continue
        u = (x-cx)/a
        v = (y-cy-k*(x-cx))/b
        distance = abs(u*u+v*v-1)/np.maximum(2*np.hypot((u-k*v*a/b)/a,v/b),1e-6)
        good = distance<2.1
        if good.sum()<90:
            continue
        sectors = np.histogram(np.arctan2(v[good],u[good]),bins=36,range=(-np.pi,np.pi))[0]
        score = np.minimum(sectors,7).sum()
        if best is None or score>best[0] or (i>=len(samples) and score>=best[0]*.97):
            best = (score,good,(cx,cy,a,b,k))
    return best[2] if best and best[0]>=160 else None


def solve(ellipse, stripe, band, length, width, radius, *, near=False, distributed=False):
    """Un círculo unidad con diámetro x=0 y banda y=±ancho/(2R)."""
    cx,cy,a,b,k = ellipse
    slope,offset = stripe
    d = -cx/a
    if abs(d)>=1:
        return None
    basis = np.array([[a,0,cx],[k*a,b,cy],[0,0,1.]])
    undo = np.array([[1.,slope,offset],[0,1,0],[0,0,1]])
    boost_x = np.array([[1.,0,d],[0,np.sqrt(1-d*d),0],[d,0,1.]])
    B = undo @ basis @ boost_x
    crossing = np.array([-band[0],1.,-band[1]]) @ B
    if abs(crossing[1])<1e-8:
        return None
    v = -crossing[2]/crossing[1]
    u = (1 if near else -1)*width/(2*radius)
    if abs(1-u*v)<1e-8:
        return None
    t = (v-u)/(1-u*v)
    if abs(t)>=.95:
        return None
    boost_y = np.array([[np.sqrt(1-t*t),0,0],[0,1,t],[0,t,1]])
    field = np.array([[radius,0,length/2],[0,radius,width/2],[0,0,1]])
    M = B @ boost_y @ np.linalg.inv(field)
    corners = np.array([[0,0,1],[length,0,1],[0,width,1],[length,width,1]])
    if near and distributed:
        # Una esquina próxima puede quedar detrás del plano de cámara. Verificar
        # el dominio de los rayos observados, no las esquinas fuera de imagen.
        rays = np.array([[0,390,1],[959,390,1],[0,539,1],[959,539,1]])
        if np.min(rays @ np.linalg.inv(M)[2]) <= 0:
            return None
    elif np.min(corners@M[2]) < (.02 if near else .08):
        return None
    return np.linalg.inv(M)


def near_band(frame):
    """Tramo pintado de la banda de primer plano. Requiere que alcance un borde."""
    gray = frame.min(axis=2).astype('f')
    mask = gray-np.maximum(np.roll(gray,8,0),np.roll(gray,-8,0)) > 45
    mask[:390] = False
    mask[-8:] = False
    lines = cv2.HoughLinesP(mask.astype('uint8'),1,np.pi/720,65,minLineLength=120,maxLineGap=20)
    if lines is None:
        return None
    choices = []
    for x1,y1,x2,y2 in lines.reshape(-1,4):
        if abs(x2-x1)<120 or abs(y2-y1)>.38*abs(x2-x1):
            continue
        if min(x1,x2)>15 and max(x1,x2)<944:
            continue
        m = (y2-y1)/(x2-x1)
        b = y1-m*x1
        y,x = np.where(mask)
        close = abs(y-m*x-b)<6
        if len(np.unique(x[close]))<120:
            continue
        m,b = np.polyfit(x[close],y[close],1)
        choices.append((close.sum(),m,b))
    return max(choices)[1:] if choices else None


def estimate(image, stripe, length, width, radius, *, near=False, distributed=False):
    if stripe is None:
        return None
    h,w = image.shape[:2]
    frame = cv2.resize(image,(960,540),interpolation=cv2.INTER_AREA)
    band = near_band(frame) if near else far_band(frame)
    if band is None:
        return None
    scale = np.array([[960/w,0,480/w-.5],[0,540/h,270/h-.5],[0,0,1]])
    pts = np.column_stack((stripe,np.ones(2))) @ scale.T
    if abs(pts[1,1]-pts[0,1])<100:
        return None
    m = (pts[1,0]-pts[0,0])/(pts[1,1]-pts[0,1])
    line = m,pts[0,0]-m*pts[0,1]
    # En modo cercano se excluye la grada sin consultar la banda lejana.
    roi = (0,110) if near else band
    points = circle_pixels(frame,line,roi)
    ellipse = find_ellipse(points)
    if ellipse is None:
        return None
    if distributed:
        ellipse = constrain_band(ellipse,points,line,band)
        if ellipse is None:
            return None
    H = solve(ellipse,line,band,length,width,radius,near=near,distributed=distributed)
    return None if H is None else H @ scale


def constrain_band(ellipse, points, stripe, band):
    """Refina el arco haciendo que la banda completa sea paralela al eje largo del campo."""
    from scipy.optimize import least_squares
    m, offset = stripe
    slope, intercept = band
    p, q, r = -slope, 1-slope*m, -slope*offset-intercept
    if abs(q)<1e-6:
        return None

    def constrained(params):
        cx,cy,a,b = params
        # La primera componente de la recta tras boost_x debe anularse.
        k = (cx*(p*cx+q*cy+r)/(a*a)-p)/q
        return cx,cy,a,b,k

    def residual(el, pts):
        cx,cy,a,b,k = el
        u = (pts[:,0]-cx)/a
        v = (pts[:,1]-cy-k*(pts[:,0]-cx))/b
        return (u*u+v*v-1)/np.maximum(2*np.hypot(u/a-k*v/b,v/b),1e-6)

    inliers = points[np.abs(residual(ellipse,points))<2.1].astype(float)
    if len(inliers)<90:
        return None
    initial = np.asarray(ellipse[:4])
    delta = np.array([.1*initial[2],4,.08*initial[2],.1*initial[3]])
    result = least_squares(lambda x: residual(constrained(x),inliers), initial,
                           bounds=(initial-delta,initial+delta), loss='soft_l1')
    el = constrained(result.x)
    if not result.success or abs(el[4])>.32 or np.median(abs(result.fun))>1.8:
        return None
    return el
