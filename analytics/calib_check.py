"""Control automático de la calidad de la calibración: ¿caen las líneas del campo proyectadas sobre las líneas
blancas reales del césped?

En N fotogramas repartidos con calibración: se detectan los trazos blancos de la imagen (fixedcal.line_pixels), se
proyectan las líneas del campo del perfil (segments_for) con la homografía inversa, y se mide qué parte de los
puntos proyectados visibles cae a menos de TOL píxeles de un trazo real. Puntuación = mediana entre fotogramas.
  - ≥ GOOD: buena · entre BAD y GOOD: dudosa · < BAD: mala (avisar al usuario y proponer calibrar a mano).
No necesita etiquetas: sirve para cualquier vídeo nuevo.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .fixedcal import line_pixels, segments_for

GOOD, BAD = 0.45, 0.25
N_FRAMES = 16


def _samples(pitch, step=0.5):
    pts = []
    for ax, val, a, b in segments_for(pitch):
        s = np.arange(a, b + 1e-6, step)
        pts.append(np.c_[np.full_like(s, val), s] if ax == "x" else np.c_[s, np.full_like(s, val)])
    return np.vstack(pts).astype(np.float32)


def score_frame(img: np.ndarray, H_img2field: np.ndarray, pitch) -> float | None:
    try:
        Hi = np.linalg.inv(H_img2field)
    except np.linalg.LinAlgError:
        return None
    P = _samples(pitch)
    q = cv2.perspectiveTransform(P.reshape(-1, 1, 2), Hi).reshape(-1, 2)
    return _score_projected(img, q, pitch)


def score_fixed_frame(img: np.ndarray, cam, pitch) -> float | None:
    """Control con cámara fija incluyendo distorsión radial y puntos delante de cámara."""
    points = _samples(pitch)
    visible = cam.in_view(points)
    if not visible.any():
        return None
    return _score_projected(img, cam.field_to_image(points[visible]), pitch)


def _score_projected(img: np.ndarray, q: np.ndarray, pitch) -> float | None:
    h, w = img.shape[:2]
    vis = np.isfinite(q).all(axis=1) & (q[:, 0] >= 0) & (q[:, 0] < w) & (q[:, 1] >= 0.15 * h) & (q[:, 1] < h)   # fuera la grada de arriba
    if vis.sum() < 40:
        return None
    from .refine import set_line_color
    set_line_color(getattr(pitch, "line_color", "white"))
    px = line_pixels(img, max_pts=40000, subpixel=False)
    # solo trazos sobre el césped (la grada y los anuncios también tienen "líneas" blancas)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    from .refine import pitch_mask
    grass = pitch_mask(img)                              # color del césped de este vídeo (también seco o marrón)
    if len(px):
        xi, yi = px[:, 0].astype(int).clip(0, w - 1), px[:, 1].astype(int).clip(0, h - 1)
        px = px[grass[yi, xi] > 0]
    if len(px) < 30:
        return 0.0
    tol = max(4.0, 8.0 * h / 1080)                     # ~8 px en 1080p: el trazo mide 4-10 px
    d, _ = cKDTree(px).query(q[vis], distance_upper_bound=tol * 3)
    return float((d <= tol).mean())


def check(video: Path, homs: dict, pitch, n_frames: int = N_FRAMES, camera=None) -> dict:
    """homs: {frame: H imagen→campo}. Devuelve {score, label, frames}."""
    frames = sorted(homs)
    if not frames:
        return dict(score=None, label="sin_calibracion", frames=0)
    pick = [frames[int(i)] for i in np.linspace(0, len(frames) - 1, min(n_frames, len(frames)))]
    cap = cv2.VideoCapture(str(video))
    scores, per = [], []
    for f in pick:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(f)); ok, img = cap.read()
        if not ok:
            continue
        s = score_fixed_frame(img, camera, pitch) if camera is not None else score_frame(img, np.asarray(homs[f], float), pitch)
        if s is not None:
            scores.append(s); per.append((int(f), round(float(s), 3)))
    cap.release()
    if not scores:
        return dict(score=None, label="sin_lineas", frames=0)
    sc = float(np.median(scores))
    label = "buena" if sc >= GOOD else "dudosa" if sc >= BAD else "mala"
    worst = [f for f, v in sorted(per, key=lambda x: x[1]) if v < GOOD][:4]   # dónde marcar puntos primero
    return dict(score=round(sc, 3), label=label, frames=len(scores), per_frame=per, worst=sorted(worst))
