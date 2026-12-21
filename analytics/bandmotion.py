"""Propagación corta entre dos calibraciones, en imágenes de 960 × 540."""
import cv2
import numpy as np


def motion(first, second):
    """Movimiento de la textura del césped. Ignora la grada y exige soporte espacial."""
    mask = np.zeros(first.shape,np.uint8)
    mask[145:510,10:940] = 255
    pts = cv2.goodFeaturesToTrack(first,700,.001,11,mask=mask,blockSize=5)
    if pts is None or len(pts)<35:
        return None
    opts = dict(winSize=(23,23),maxLevel=3)
    dst,ok,_ = cv2.calcOpticalFlowPyrLK(first,second,pts,None,**opts)
    rev,valid,_ = cv2.calcOpticalFlowPyrLK(second,first,dst,None,**opts)
    src = pts.reshape(-1,2)
    dst = dst.reshape(-1,2)
    keep = (ok.ravel()>0)&(valid.ravel()>0)&(np.linalg.norm(src-rev.reshape(-1,2),axis=1)<.6)
    if keep.sum()<30:
        return None
    H,inliers = cv2.findHomography(src[keep],dst[keep],cv2.RANSAC,1.3)
    if H is None or inliers.mean()<.5:
        return None
    support = src[keep][inliers.ravel()>0]
    if len(support)<30 or cv2.contourArea(cv2.convexHull(support)) < first.size*.21:
        return None
    test = np.float32([[0,140],[960,140],[960,540],[0,540]])
    mapped = cv2.perspectiveTransform(test[None],H)[0]
    if np.max(np.linalg.norm(mapped-test,axis=1))>65 or not np.isfinite(mapped).all():
        return None
    return H


def interpolate(left,right,steps,limit=12):
    """Cada paso lleva píxeles de i a i+1. Rechaza huecos si divergen las dos rutas."""
    if len(steps)<2 or any(step is None for step in steps):
        return {}
    A = [left]
    for step in steps:
        A.append(A[-1] @ np.linalg.inv(step))
    B = [right]
    for step in reversed(steps):
        B.append(B[-1] @ step)
    B.reverse()
    sample = np.array([[200,170,1],[760,170,1],[760,425,1],[200,425,1],[480,300,1]],float).T
    result = {}
    for i,(a,b) in enumerate(zip(A,B)):
        def normalized(M):
            scale = M[2] @ sample[:,-1]
            return M/scale if abs(scale)>1e-10 else None
        a,b = normalized(a),normalized(b)
        if a is None or b is None:
            return {}
        for transform in (np.linalg.solve(a,b), np.linalg.solve(b,a)):
            q = transform @ sample
            if (q[2]<=0).any() or not np.isfinite(q).all():
                return {}
            if np.linalg.norm(q[:2]/q[2]-sample[:2],axis=0).max()>limit:
                return {}
        if 0<i<len(steps):
            alpha = i/len(steps)
            result[i] = a*(1-alpha)+b*alpha
    return result


def transported_median(calibrations, flow, radius=5):
    """Transporta cada observación al instante central antes de agregarla."""
    result = {}
    anchors = np.float64([[180,160,1],[780,160,1],[780,415,1],[180,415,1],[480,300,1]]).T
    for i,base in calibrations.items():
        neighbors = [base]
        for direction in [-1,1]:
            transition = np.eye(3)
            for j in range(i+direction,i+direction*(radius+1),direction):
                step = flow.get(min(j,j-direction))
                if step is None or j not in calibrations:
                    break
                transition = (step if direction>0 else np.linalg.inv(step)) @ transition
                neighbors.append(calibrations[j] @ transition)
        if len(neighbors)<3:
            result[i] = base
            continue
        candidates = []
        for matrix in neighbors:
            q = matrix @ anchors
            if (abs(q[2])<1e-8).any() or np.min(q[2])*np.max(q[2])<=0:
                continue
            candidates.append(q[:2]/q[2])
        result[i] = base
        if len(candidates)>=3:
            target = np.median(candidates,axis=0)
            H,_ = cv2.findHomography(anchors[:2].T,target.T,0)
            if H is not None and np.isfinite(H).all() and np.linalg.cond(H)<1e8:
                result[i] = H
    return result


def jitter(calibrations, flow):
    """Desplazamiento aparente de marcas virtuales del césped en metros de plantilla."""
    pts = np.float64([[240,170,1],[720,170,1],[480,300,1],[240,400,1],[720,400,1]]).T
    drift = []
    for i,M in flow.items():
        if M is None or i not in calibrations or i+1 not in calibrations:
            continue
        a = calibrations[i] @ pts
        b = calibrations[i+1] @ M @ pts
        drift.extend(np.linalg.norm(a[:2]/a[2]-b[:2]/b[2],axis=0))
    return dict(n=len(drift),quantiles=np.percentile(drift,[50,95]).tolist() if drift else [])


def bridge_gaps(raw, flow, stripes, fps, length, cuts=()):
    """Puentes de hasta 3 s. Cada corte indica el primer fotograma del plano siguiente.

    Para superar un segundo exigimos una segunda pareja de anclas directas,
    acuerdo geométrico y pintura visible en cada tercio del intervalo.
    """
    from .midline import compare_midline
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("FPS inválidos")
    keys = sorted(raw)
    breaks = set(cuts)
    extra, diagnostics = {}, []

    def path(a,b):
        if any(k in breaks for k in range(a+1,b+1)):
            return {}
        steps = [flow.get(k) for k in range(a,b)]
        if any(m is None or not np.isfinite(m).all() for m in steps):
            return {}
        try:
            return {a+n:H for n,H in interpolate(raw[a],raw[b],steps).items()}
        except np.linalg.LinAlgError:
            return {}

    for index,(a,b) in enumerate(zip(keys,keys[1:])):
        if b-a<=1:
            continue
        row = dict(left=a,right=b,added=0)
        diagnostics.append(row)
        if b-a>fps*3:
            row['reason'] = 'duration'
            continue
        proposal = path(a,b)
        if not proposal:
            row['reason'] = 'motion_or_cut'
            continue
        if b-a>fps:
            if index==0 or index+2>=len(keys):
                row['reason'] = 'missing_anchors'
                continue
            l,r = keys[index-1],keys[index+2]
            second = path(l,r) if max(a-l,r-b)<=fps*.25 else {}
            if not second:
                row['reason'] = 'second_path'
                continue
            pts = np.float64([[180,160,1],[780,160,1],[780,425,1],[180,425,1],[480,300,1]]).T
            differences = []
            evidence = [0,0,0]
            failed = False
            for i,H in proposal.items():
                try:
                    q = np.linalg.solve(second[i],H @ pts)
                except np.linalg.LinAlgError:
                    failed = True
                    break
                if not np.isfinite(q).all() or np.min(q[2])*np.max(q[2])<=0:
                    failed = True
                    break
                differences.append(float(np.linalg.norm(q[:2]/q[2]-pts[:2],axis=0).max()))
                check = compare_midline(stripes.get(i),H,length,960)
                if check:
                    if not check['aligned']:
                        failed = True
                        break
                    evidence[3*(i-a)//(b-a)] += 1
            row.update(agreement_px=max(differences,default=None),paint=evidence)
            if failed or min(evidence)<2 or max(differences)>8:
                row['reason'] = 'insufficient_consensus'
                continue
        extra.update(proposal)
        row.update(added=len(proposal),reason='accepted')
    return extra,diagnostics


def anchor_consensus(raw, flow, radius=8, tolerance=12):
    """Seleccionar anclas directas confirmadas por otras dos al compensar la cámara.

    Solo se conserva la observación original. Un salto de plano interrumpe el recorrido.
    """
    pts = np.float64([[200,170,1],[760,170,1],[760,425,1],[200,425,1],[480,300,1]]).T
    accepted = {}
    for i,base in raw.items():
        confirmations = 0
        for direction in [-1,1]:
            transition = np.eye(3)
            for j in range(i+direction,i+direction*(radius+1),direction):
                step = flow.get(min(j,j-direction))
                if step is None or not np.isfinite(step).all():
                    break
                try:
                    transition = (step if direction>0 else np.linalg.inv(step)) @ transition
                    if j not in raw:
                        continue
                    q = np.linalg.solve(raw[j] @ transition,base @ pts)
                except np.linalg.LinAlgError:
                    break
                if not np.isfinite(q).all() or np.min(q[2])*np.max(q[2])<=0:
                    continue
                if np.linalg.norm(q[:2]/q[2]-pts[:2],axis=0).max()<=tolerance:
                    confirmations += 1
        if confirmations>=2:
            accepted[i] = base
    return accepted


def robust_series(calibrations, flow, fps):
    """Media local robusta en coordenadas del cuadro central, sin atravesar huecos."""
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError('FPS inválidos')
    sigma = max(1.,fps*.12)
    radius = round(3*sigma)
    probes = np.float64([[180,160,1],[780,160,1],[780,425,1],[180,425,1],[480,300,1]]).T
    result = dict(calibrations)
    for i,base in calibrations.items():
        neighbors = [(0,base)]
        for direction in [-1,1]:
            transition = np.eye(3)
            for n in range(1,radius+1):
                j = i+n*direction
                step = flow.get(min(j,j-direction))
                if j not in calibrations or step is None or not np.isfinite(step).all():
                    break
                try:
                    transition = (step if direction>0 else np.linalg.inv(step)) @ transition
                except np.linalg.LinAlgError:
                    break
                neighbors.append((n,calibrations[j] @ transition))
        weights,matrices,coords = [],[],[]
        for n,H in neighbors:
            q = H @ probes
            if not np.isfinite(q).all() or q[2].min()*q[2].max()<=0:
                continue
            matrices.append(H/q[2,-1])
            coords.append(q[:2]/q[2])
            weights.append(np.exp(-.5*(n/sigma)**2))
        if len(coords)<3:
            continue
        coords = np.array(coords)
        residual = np.linalg.norm(coords-np.median(coords,axis=0),axis=1).max(axis=1)
        scale = max(.08,1.5*np.median(residual))
        weights = np.array(weights)/(1+(residual/scale)**2)
        H = np.average(matrices,axis=0,weights=weights)
        if np.isfinite(H).all() and np.linalg.cond(H)<1e8:
            result[i] = H
    return result
