"""Corrige los puntos 30 y 31 del modelo de puntos del campo (bordes izquierdo y derecho del círculo central).

Examen SN-GSR-2025 (tests/eval_gsr.py): en planos de la cámara principal a la altura del medio campo, el modelo pone
estos dos puntos hacia la mitad del radio en vez de en la línea del círculo. Como los demás puntos visibles (13–16)
están todos en la línea de medio campo, son los únicos que fijan la escala a lo largo del campo y la calibración sale
estirada (×1,5 en el largo). Aquí se busca en la imagen la línea blanca del círculo a lo largo de la recta 30–31,
hacia fuera desde el centro, y se mueve cada punto a donde está de verdad.
"""
from __future__ import annotations

import cv2
import numpy as np

HALF = (13, 14, 15, 16)          # puntos de la línea de medio campo (arriba, círculo arriba, círculo abajo, abajo)


def _line_pixels(img: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    v, s = hsv[..., 2], hsv[..., 1]
    tophat = cv2.morphologyEx(v, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    return ((tophat > 18) & (s < 110)).astype(np.uint8)


def _intersect(p1, p2, p3, p4):
    d1, d2 = p2 - p1, p4 - p3
    den = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(den) < 1e-6:
        return None
    t = ((p3[0] - p1[0]) * d2[1] - (p3[1] - p1[1]) * d2[0]) / den
    return p1 + t * d1


def refine(img: np.ndarray, xy: np.ndarray, conf: np.ndarray, thr: float = 0.5) -> np.ndarray:
    """Devuelve una copia de xy con los puntos 30 y 31 llevados a la línea del círculo (si se encuentra)."""
    xy = np.asarray(xy, float).copy()
    if len(xy) < 32 or conf[30] < thr or conf[31] < thr:
        return xy
    a, b = xy[30], xy[31]
    half = [xy[i] for i in HALF if conf[i] >= thr]
    c = None
    if len(half) >= 2:
        c = _intersect(a, b, half[0], half[-1])
    if c is None:
        c = (a + b) / 2
    lines = cv2.dilate(_line_pixels(img), np.ones((3, 3), np.uint8))
    H, W = lines.shape
    d = b - a
    n = np.linalg.norm(d)
    if n < 10:
        return xy
    d /= n
    for k, sgn in ((30, -1.0), (31, 1.0)):
        r0 = float(np.dot(xy[k] - c, d) * sgn)          # distancia actual al centro, a lo largo de la recta
        if r0 <= 5:
            continue
        hit = None
        for r in np.arange(r0 * 0.9, r0 * 2.6, 1.0):    # hacia fuera: el modelo se queda corto, no largo
            x, y = (c + sgn * r * d).astype(int)
            if not (0 <= x < W and 0 <= y < H):
                break
            if lines[y, x]:
                hit = r
                break
        if hit is not None:
            xy[k] = c + sgn * hit * d
    return xy


def drop_border(xy: np.ndarray, conf: np.ndarray, wh, margin: float = 0.015) -> np.ndarray:
    """Confianza a cero para los puntos pegados al borde o fuera de la imagen: el modelo los «inventa» (puntos que no
    se ven) con confianza alta y desvían la calibración (examen SN-GSR)."""
    conf = np.asarray(conf, float).copy()
    w, h = wh
    mx, my = w * margin, h * margin
    xy = np.asarray(xy, float)
    bad = (xy[:, 0] < mx) | (xy[:, 0] > w - mx) | (xy[:, 1] < my) | (xy[:, 1] > h - my)
    conf[bad] = 0.0
    return conf

