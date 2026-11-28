"""Calibración conjunta de una cámara PTZ de posición fija a partir de la elipse del círculo central y la línea central.

Cada fotograma aporta una elipse E_i y una recta L_i detectadas en la imagen. La cámara física tiene una posición
C = (X, Y, Z) común a todos; por fotograma solo cambian guiñada ψ, cabeceo θ y focal f (alabeo 0).
El coste es analítico y suave: los puntos del círculo proyectados deben caer sobre E_i, y los de la línea central,
sobre L_i. Con varios fotogramas de zoom y orientación distintos la posición queda determinada (con uno solo, no).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from . import ptz
from .ellipse_cal import conic_dist

_A = np.linspace(0, 2 * np.pi, 72, endpoint=False)
CIRC = np.c_[52.5 + 9.15 * np.cos(_A), 34.0 + 9.15 * np.sin(_A), np.zeros(72)]
LINE = np.c_[np.full(40, 52.5), np.linspace(0, 68, 40), np.zeros(40)]
BIG = 400.0


def frame_cost(C, psi, theta, f, E, p0, d, w_line=1.0):
    """Residuo medio (px) del círculo y la línea central proyectados frente a la elipse y la recta detectadas."""
    Hfi = ptz.homography(C, psi, theta, 0.0, f)
    out = []
    for P, kind in ((CIRC, "c"), (LINE, "l")):
        q = np.c_[P[:, :2], np.ones(len(P))] @ Hfi.T
        if np.any(q[:, 2] <= 1e-6):                      # parte del dibujo detrás de la cámara
            return BIG, BIG
        q = q[:, :2] / q[:, 2:3]
        if kind == "c":
            out.append(float(np.mean(conic_dist(E, q))))
        else:
            dist = np.abs((q[:, 0] - p0[0]) * d[1] - (q[:, 1] - p0[1]) * d[0])
            out.append(float(np.mean(dist)))
    return out[0], out[1]


def fit_frame(C, E, p0, d, rng, n=400):
    """(coste, psi, theta, f) mínimos para una posición C dada: muestreo + ajuste local de 3 parámetros."""
    psi0 = np.arctan2(34.0 - C[1], 52.5 - C[0])
    cands = []
    for _ in range(n):
        psi = psi0 + rng.uniform(-1.2, 1.2); th = rng.uniform(0.02, 0.9)
        f = float(np.exp(rng.uniform(np.log(200), np.log(3500))))
        c, l = frame_cost(C, psi, th, f, E, p0, d)
        cands.append((c + l, psi, th, f))
    cands.sort()
    best = None
    for c0, psi, th, f in cands[:3]:
        def r(x):
            c, l = frame_cost(C, x[0], x[1], np.exp(x[2]), E, p0, d)
            return [c, l]
        try:
            sol = least_squares(r, [psi, th, np.log(f)], diff_step=1e-3, max_nfev=40,
                                bounds=([-7, 0.01, np.log(120)], [7, 1.4, np.log(5000)]))
        except Exception:
            continue
        if best is None or sol.cost < best[0]:
            best = (sol.cost, sol.x)
    if best is None:
        return BIG, None
    c, l = frame_cost(C, best[1][0], best[1][1], np.exp(best[1][2]), E, p0, d)
    return c + l, dict(psi=float(best[1][0]), theta=float(best[1][1]), f=float(np.exp(best[1][2])))


def search_position(frames, rng, grid=None, trim=0.6):
    """Recorre posiciones candidatas y devuelve la lista ordenada por coste (media recortada de los mejores fotogramas)."""
    if grid is None:
        grid = [(x, y, z) for x in range(20, 95, 10) for y in list(range(-100, -2, 14)) + list(range(70, 170, 14))
                for z in (1.5, 3, 5, 8, 12)]
    res = []
    for C in grid:
        cs = np.array([fit_frame(C, fr["E"], fr["p0"], fr["d"], rng, n=150)[0] for fr in frames])
        k = max(3, int(trim * len(cs)))
        res.append((float(np.mean(np.sort(cs)[:k])), C))
    res.sort(key=lambda r: r[0])
    return res


# ---------------------------------------------------------------- búsqueda en rejilla vectorizada
def _rot_batch(psi, theta):
    """Rotaciones (N,3,3) con filas (derecha, abajo, adelante) para un lote de (psi, theta), alabeo 0."""
    ct, st, cp, sp = np.cos(theta), np.sin(theta), np.cos(psi), np.sin(psi)
    fwd = np.stack([ct * cp, ct * sp, -st], axis=1)
    right = np.stack([fwd[:, 1], -fwd[:, 0], np.zeros_like(psi)], axis=1)       # fwd x up
    right /= np.linalg.norm(right, axis=1, keepdims=True)
    down = np.cross(fwd, right)
    return np.stack([right, down, fwd], axis=1)


def batch_cost(C, psi, theta, f, E, p0, d):
    """(coste círculo, coste línea) en px para N cámaras (psi, theta, f) con posición común C. +BIG si algo queda detrás."""
    R = _rot_batch(psi, theta)
    C = np.asarray(C, float)
    res = []
    for P, kind in ((CIRC, "c"), (LINE, "l")):
        cam = np.einsum("nij,mj->nmi", R, P - C)                                  # (N, M, 3)
        z = cam[..., 2]
        behind = (z <= 1e-3).any(axis=1)
        zz = np.where(z <= 1e-3, 1.0, z)
        u = 480.0 + f[:, None] * cam[..., 0] / zz
        v = 270.0 + f[:, None] * cam[..., 1] / zz
        if kind == "c":
            X = np.stack([u, v, np.ones_like(u)], axis=-1)
            EX = X @ E.T
            num = np.einsum("nmi,nmi->nm", X, EX) ** 2
            den = EX[..., 0] ** 2 + EX[..., 1] ** 2 + 1e-12
            dist = np.sqrt(num / (4 * den)).mean(axis=1)
        else:
            dist = np.abs((u - p0[0]) * d[1] - (v - p0[1]) * d[0]).mean(axis=1)
        res.append(np.where(behind, BIG, np.minimum(dist, BIG)))
    return res[0], res[1]


def fit_frame_grid(C, E, p0, d, top=12):
    """Rejilla densa de (psi, theta, f) + ajuste local de las mejores. Devuelve (coste, dict) para la posición C."""
    psi0 = np.arctan2(34.0 - C[1], 52.5 - C[0])
    psis = psi0 + np.arange(-1.3, 1.3001, 0.035)
    ths = np.arange(0.02, 0.95, 0.02)
    fs = np.exp(np.arange(np.log(180), np.log(3800), 0.07))
    PS, TH, FS = np.meshgrid(psis, ths, fs, indexing="ij")
    PS, TH, FS = PS.ravel(), TH.ravel(), FS.ravel()
    best_idx = []
    CH = 40000
    allc = np.empty(len(PS))
    for i in range(0, len(PS), CH):
        c, l = batch_cost(C, PS[i:i + CH], TH[i:i + CH], FS[i:i + CH], E, p0, d)
        allc[i:i + CH] = c + l
    order = np.argsort(allc)[:top]
    best = None
    for k in order:
        def r(x):
            c, l = batch_cost(C, np.array([x[0]]), np.array([x[1]]), np.array([np.exp(x[2])]), E, p0, d)
            return [c[0], l[0]]
        try:
            sol = least_squares(r, [PS[k], TH[k], np.log(FS[k])], diff_step=1e-3, max_nfev=60,
                                bounds=([-7, 0.01, np.log(120)], [7, 1.4, np.log(5000)]))
        except Exception:
            continue
        if best is None or sol.cost < best[0]:
            best = (sol.cost, sol.x)
    if best is None:
        return BIG, None
    c, l = r(best[1])
    return c + l, dict(psi=float(best[1][0]), theta=float(best[1][1]), f=float(np.exp(best[1][2])))
