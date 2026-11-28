"""Modelo de cámara PTZ con posición fija: C = (X, Y, Z) compartida por todo el partido;
por fotograma solo cambian la orientación (guiñada ψ, cabeceo θ, alabeo ρ) y el zoom f.

Coordenadas del mundo: X a lo largo del campo, Y a lo ancho (0..68), Z hacia arriba, césped en Z=0.
Imagen de 960x540 con punto principal en el centro.

H campo->imagen = K · [r1 r2 -R·C] (columnas de la rotación para X e Y, y el vector de traslación).
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.optimize import least_squares

from .refine import line_mask
from .register import CIRCLE, CLINE, MATCH_PX, W, H, _proj, _vis

CX, CY = W / 2.0, H / 2.0


def rotation(psi: float, theta: float, rho: float = 0.0) -> np.ndarray:
    """Filas = (derecha, abajo, adelante) de la cámara en coordenadas del mundo."""
    fwd = np.array([np.cos(theta) * np.cos(psi), np.cos(theta) * np.sin(psi), -np.sin(theta)])
    right = np.cross(fwd, [0.0, 0.0, 1.0]); right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    c, s = np.cos(rho), np.sin(rho)
    r2, d2 = c * right + s * down, -s * right + c * down
    return np.stack([r2, d2, fwd])


def homography(C, psi, theta, rho, f) -> np.ndarray:
    """H campo (X, Y, 1) -> imagen (u, v, 1)."""
    R = rotation(psi, theta, rho)
    K = np.array([[f, 0, CX], [0, f, CY], [0, 0, 1.0]])
    Hm = K @ np.c_[R[:, 0], R[:, 1], -R @ np.asarray(C, float)]
    return Hm / Hm[2, 2]


def decompose(H_fi: np.ndarray):
    """Aproxima H campo->imagen por (C, psi, theta, rho, f): útil para inicializar. None si no es plausible."""
    Hn = H_fi / np.linalg.norm(H_fi[:, 0])
    K0 = np.array([[1, 0, CX], [0, 1, CY], [0, 0, 1.0]])
    M = np.linalg.inv(K0) @ Hn
    f2 = -(M[0, 0] * M[0, 1] + M[1, 0] * M[1, 1]) / (M[2, 0] * M[2, 1] + 1e-12)
    if not np.isfinite(f2) or f2 <= 1e4 or f2 > 1e7:
        return None
    return float(np.sqrt(f2))


def _dense_model(step=0.06):
    """Todas las líneas del campo muy densamente muestreadas (para dibujarlas como puntos)."""
    from .refine import MODEL  # noqa: F401  (el modelo base se vuelve a muestrear aquí con otro paso)
    from . import refine
    return refine.model_points(step)


DENSE = None


def thin_lines(lines: np.ndarray, max_half_width=2.6, grow=7) -> np.ndarray:
    """Quita de la máscara las manchas compactas gruesas (camisetas, piernas), pero NO los trazos alargados:
    cerca de la cámara una línea del campo puede medir 8-10 px de ancho y sigue siendo una línea."""
    inner = distance_transform_edt(lines)
    thick = (inner > max_half_width).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(thick, connectivity=8)
    drop = np.zeros(n, bool)
    for k in range(1, n):
        area = stats[k][4]
        if area < 30:
            drop[k] = True
            continue
        ys, xs = np.nonzero(lab == k)
        ev = np.linalg.eigvalsh(np.cov(np.c_[xs, ys].T) + 1e-6 * np.eye(2))     # ejes principales del trazo
        length, width = 4 * np.sqrt(ev[1]), 4 * np.sqrt(max(ev[0], 1e-6))
        drop[k] = not (length >= 40 and length / width >= 4.5)          # diagonal o no, una línea es alargada
    drop_mask = drop[lab].astype(np.uint8)
    drop_mask = cv2.dilate(drop_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1)))
    return (lines.astype(np.uint8) & (1 - drop_mask)).astype(np.uint8)


def long_line_pixels(lines: np.ndarray, min_diag=70, max_pts=500, rng=None):
    """Píxeles de líneas largas y finas de la máscara (descarta manchas pequeñas, jugadores y ruido)."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(lines, connectivity=8)
    keep = np.zeros(n, bool)
    for k in range(1, n):
        x, y, w, h, area = stats[k]
        diag = np.hypot(w, h)
        if diag >= min_diag and area < 0.35 * w * h + 80:      # alargada, no una mancha rellena
            keep[k] = True
    ys, xs = np.nonzero(keep[lab])
    if len(xs) > max_pts:
        idx = (rng or np.random.default_rng(0)).choice(len(xs), max_pts, replace=False)
        ys, xs = ys[idx], xs[idx]
    return np.c_[xs, ys].astype(np.float32)


class FrameCost:
    """Coste de encaje de un fotograma, en las dos direcciones:
    - modelo -> imagen: los puntos visibles del círculo y la línea central deben caer sobre línea blanca;
    - imagen -> modelo: las líneas largas detectadas deben quedar a poca distancia de alguna línea del modelo.
    El segundo término impide que el círculo colapse sobre unos pocos píxeles de ruido."""

    def __init__(self, img: np.ndarray, boxes=None, trunc=40.0, half=True):
        global DENSE
        if DENSE is None:
            DENSE = _dense_model()
        self.s = 0.5 if half else 1.0
        lines, _ = line_mask(img, boxes, relaxed=True)
        lines = thin_lines(lines)
        self.lines = lines
        self.dist = distance_transform_edt(1 - lines).astype(np.float32)
        self.trunc = trunc
        self.blur = cv2.GaussianBlur(np.minimum(self.dist, trunc), (0, 0), 5)
        self.P = np.vstack([CIRCLE, CLINE])
        self.w = np.r_[np.full(len(CIRCLE), 1.0), np.full(len(CLINE), 1.6)]
        self.mask_px = long_line_pixels(lines)
        self.size = (int(W * self.s), int(H * self.s))

    def _model_dist(self, Hfi):
        p, ok = _vis(Hfi, DENSE, margin=0)
        canvas = np.full((self.size[1], self.size[0]), 255, np.uint8)
        q = np.round(p[ok] * self.s).astype(int)
        q = q[(q[:, 0] >= 0) & (q[:, 0] < self.size[0]) & (q[:, 1] >= 0) & (q[:, 1] < self.size[1])]
        if len(q) == 0:
            return None
        canvas[q[:, 1], q[:, 0]] = 0
        return distance_transform_edt(canvas).astype(np.float32) / self.s

    def __call__(self, C, psi, theta, rho, f, fine=False, min_vis=70):
        Hfi = homography(C, psi, theta, rho, f)
        p, ok = _vis(Hfi, self.P, margin=0)
        if ok.sum() < min_vis:
            return 1e3
        q = np.clip(np.round(p[ok]).astype(int), [0, 0], [W - 1, H - 1])
        fwd = np.minimum((self.dist if fine else self.blur)[q[:, 1], q[:, 0]], self.trunc)
        fwd = float((fwd * self.w[ok]).sum() / self.w[ok].sum())
        rev = self.trunc
        if len(self.mask_px):
            md = self._model_dist(Hfi)
            if md is not None:
                m = np.clip(np.round(self.mask_px * self.s).astype(int), [0, 0], [self.size[0] - 1, self.size[1] - 1])
                rev = float(np.minimum(md[m[:, 1], m[:, 0]], self.trunc).mean())
        return fwd + 1.2 * rev


def fit_frame(cost: FrameCost, C, rng, n=300, theta_rng=(0.08, 0.9), f_rng=(250, 2800), psi_hint=None):
    """Mejor (psi, theta, rho, f) para una posición C: muestreo aleatorio + ajuste local."""
    if psi_hint is None:
        psi_hint = np.arctan2(34.0 - C[1], 52.5 - C[0])
    best = []
    for _ in range(n):
        psi = psi_hint + rng.uniform(-0.9, 0.9)
        th = rng.uniform(*theta_rng)
        f = float(np.exp(rng.uniform(np.log(f_rng[0]), np.log(f_rng[1]))))
        best.append((cost(C, psi, th, 0.0, f), psi, th, f))
    best.sort()
    res = None
    for c0, psi, th, f in best[:5]:
        sol = least_squares(lambda x: np.atleast_1d(cost(C, x[0], x[1], x[2], np.exp(x[3]))), [psi, th, 0.0, np.log(f)],
                            diff_step=3e-3, max_nfev=50,
                            bounds=([-7, 0.02, -0.15, np.log(150)], [7, 1.3, 0.15, np.log(4000)]))
        if res is None or sol.cost < res[0]:
            res = (sol.cost, sol.x)
    c, x = res
    return float(np.sqrt(2 * c)), dict(psi=float(x[0]), theta=float(x[1]), rho=float(x[2]), f=float(np.exp(x[3])))
