"""Reubicar un plano central con referencias de otros instantes de la misma cámara."""
from dataclasses import dataclass
import cv2
import numpy as np
from .midline import compare_midline


@dataclass
class Features:
    xy: np.ndarray
    desc: np.ndarray


def extract(gray, boxes):
    if gray.shape != (540,960):
        raise ValueError("Se requiere escala 960 × 540")
    mask = np.full(gray.shape,255,np.uint8)
    mask[475:,810:] = 0
    for x1,y1,x2,y2 in boxes:
        cv2.rectangle(mask,(int(x1)-6,int(y1)-6),(int(x2)+6,int(y2)+6),0,-1)
    sift = cv2.SIFT_create(nfeatures=1700,contrastThreshold=.01)
    keys,desc = sift.detectAndCompute(gray,mask)
    if desc is None or len(keys)<30:
        return None
    return Features(np.float32([k.pt for k in keys]),desc)


def register(query, reference):
    """Transforma píxeles de la consulta a la referencia, con soporte también en el campo."""
    if query is None or reference is None:
        return None
    pairs = cv2.BFMatcher().knnMatch(query.desc,reference.desc,k=2)
    pairs = [a for a,b in pairs if a.distance<.73*b.distance]
    if len(pairs)<35:
        return None
    src = query.xy[[p.queryIdx for p in pairs]]
    dst = reference.xy[[p.trainIdx for p in pairs]]
    H,ok = cv2.findHomography(src,dst,cv2.USAC_MAGSAC,2.0)
    if H is None or not np.isfinite(H).all() or ok.mean()<.45 or ok.sum()<35:
        return None
    for xy in (src,dst):
        support = xy[ok.ravel()>0]
        if (support[:,1]>145).sum()<8 or cv2.contourArea(cv2.convexHull(support))<.12*960*540:
            return None
    corners = np.float64([[0,0,1],[960,0,1],[960,540,1],[0,540,1]]).T
    q = H @ corners
    if (q[2]<=0).any():
        return None
    area = cv2.contourArea((q[:2]/q[2]).T.astype('f'),oriented=True)
    if not .45<area/(960*540)<2.2:
        return None
    return H


def select(candidates, stripe, length, tolerance=12):
    """Elegir la proyección con más respaldo. Las referencias deben concordar en toda la vista."""
    probes = np.float64([[180,160,1],[780,160,1],[780,425,1],[180,425,1],[480,300,1]]).T
    valid = {}
    for key,H in candidates.items():
        check = compare_midline(stripe,H,length,960)
        if not check or not check['aligned']:
            continue
        q = H @ probes
        if not np.isfinite(q).all() or np.min(q[2])*np.max(q[2])<=0 or np.linalg.cond(H)>1e8:
            continue
        valid[key] = H
    best, winner = None,None
    for key,H in valid.items():
        votes = []
        for other,G in valid.items():
            q = np.linalg.solve(G,H @ probes)
            if np.min(q[2])*np.max(q[2])<=0:
                continue
            delta = np.linalg.norm(q[:2]/q[2]-probes[:2],axis=0).max()
            if delta<=tolerance:
                votes.append((other,float(delta)))
        if len(votes)<2 or len(votes)*2<=len(valid):
            continue
        score = (len(votes),-sum(v for _,v in votes))
        if best is None or score>best:
            best = score
            winner = (H,key,[k for k,_ in votes])
    return winner
