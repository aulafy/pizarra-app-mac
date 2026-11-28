"""Cámara fija PANORÁMICA (ojo de pez desplegado, >150° de ancho): el ángulo horizontal es proporcional
al píxel, cosa que una cámara estenopeica con distorsión radial no puede describir.

Modelo: cámara en C con rotación R (filas: derecha, abajo, adelante). Para un punto del campo P:
  d = R (P - C);  azimut a = atan2(dx, dz);  elevación e = atan2(dy, hypot(dx, dz))
  u = cx + f · (a + p1·a³)        v = cy + f · (g(e) + p2·e³),   g = tan (cilíndrica) o identidad
Parámetros: f, cx, cy, p1, p2, rvec(3), C(3).
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import cv2
import numpy as np
from scipy.optimize import least_squares


@dataclass
class PanoCamera:
    w: int
    h: int
    f: float
    cx: float
    cy: float
    p1: float
    p2: float
    rvec: list
    C: list
    kind: str = "equirect"           # "equirect" o "cylindrical"
    sy: float = 1.0                  # escala vertical aparte (panorámicas reescaladas de forma no uniforme)
    rms_px: float = float("nan")

    def to_dict(self) -> dict:
        d = asdict(self); d["rvec"] = list(map(float, self.rvec)); d["C"] = list(map(float, self.C)); return d

    @classmethod
    def from_dict(cls, d): return cls(**d)

    @property
    def R(self):
        return cv2.Rodrigues(np.asarray(self.rvec, float))[0]

    def _g(self, e):
        return np.tan(e) if self.kind == "cylindrical" else e

    def field_to_image(self, XY, Z=0.0):
        XY = np.atleast_2d(np.asarray(XY, float))
        P = np.c_[XY, np.broadcast_to(np.asarray(Z, float), (len(XY),))]
        d = (P - np.asarray(self.C, float)) @ self.R.T
        a = np.arctan2(d[:, 0], d[:, 2]); e = np.arctan2(d[:, 1], np.hypot(d[:, 0], d[:, 2]))
        return np.c_[self.cx + self.f * (a + self.p1 * a ** 3), self.cy + self.sy * self.f * (self._g(e) + self.p2 * e ** 3)]

    def image_to_field(self, uv):
        uv = np.atleast_2d(np.asarray(uv, float))
        ta = (uv[:, 0] - self.cx) / self.f; te = (uv[:, 1] - self.cy) / (self.f * self.sy)
        a, e = ta.copy(), (np.arctan(te) if self.kind == "cylindrical" else te.copy())
        for _ in range(30):                                  # Newton para invertir los polinomios
            fa = a + self.p1 * a ** 3 - ta; a -= fa / (1 + 3 * self.p1 * a ** 2)
            ge = self._g(e); dg = 1 / np.cos(e) ** 2 if self.kind == "cylindrical" else 1.0
            fe = ge + self.p2 * e ** 3 - te; e -= fe / (dg + 3 * self.p2 * e ** 2)
        d = np.c_[np.cos(e) * np.sin(a), np.sin(e), np.cos(e) * np.cos(a)]     # cámara
        w = d @ self.R                                                          # mundo
        C = np.asarray(self.C, float)
        t = -C[2] / w[:, 2]
        out = C[:2] + t[:, None] * w[:, :2]
        out[t <= 0] = np.nan
        return out


def _unpack(x, w, h, kind):
    return PanoCamera(w, h, float(np.exp(x[0])), float(x[1]), float(x[2]), float(x[3]), float(x[4]),
                      list(x[5:8]), list(x[8:11]), kind, sy=float(np.exp(x[11])))


def _res(x, pts, w, h, kind):
    cam = _unpack(x, w, h, kind)
    full = ~np.isnan(pts[:, 2:4]).any(axis=1)
    r = []
    if full.any():
        r.append((cam.field_to_image(pts[full, 2:4]) - pts[full, 0:2]).ravel())
    for p in pts[~full]:                                    # punto sobre línea: distancia a la curva proyectada
        if np.isnan(p[2]):
            L = np.c_[np.linspace(-3, 108, 300), np.full(300, p[3])]
        else:
            L = np.c_[np.full(200, p[2]), np.linspace(-3, 71, 200)]
        q = cam.field_to_image(L)
        r.append([np.min(np.linalg.norm(q - p[0:2], axis=1))])
    r.append([x[3] * 5, x[4] * 5])                        # prior suave: distorsión residual pequeña
    return np.concatenate([np.ravel(v) for v in r])


def fit(points, w, h, kinds=("equirect", "cylindrical"), C0=None, seed=0) -> PanoCamera:
    """points: (u, v, X, Y) (X o Y NaN = punto sobre línea). Prueba posiciones iniciales en una rejilla alrededor
    del campo (detrás de cada banda, a varias alturas) y ambas proyecciones; devuelve la de menor residuo."""
    pts = np.asarray(points, float)
    full = pts[~np.isnan(pts[:, 2:4]).any(axis=1)]
    starts = [C0] if C0 is not None else [(x, y, z) for x in (30, 52.5, 75) for y in (-25, -8, 76, 93) for z in (-5, -12, 5, 12)]
    best = None
    for kind in kinds:
        for C in starts:
            C = np.asarray(C, float)
            # orientación inicial: mirar al centroide de los puntos marcados
            look = np.r_[full[:, 2:4].mean(0), 0.0] - C; fwd = look / np.linalg.norm(look)
            up = np.array([0, 0, 1.0]) if C[2] > 0 else np.array([0, 0, -1.0])
            right = np.cross(fwd, up); right /= np.linalg.norm(right); down = np.cross(fwd, right)
            R = np.stack([right, down, fwd]); rvec = cv2.Rodrigues(R)[0].ravel()
            x0 = np.r_[np.log(w / np.pi), w / 2, h / 2, 0.0, 0.0, rvec, C, 0.0]
            try:
                sol = least_squares(_res, x0, args=(pts, w, h, kind), method="trf", loss="soft_l1", f_scale=5.0,
                                    max_nfev=3000)
            except Exception:
                continue
            if best is None or sol.cost < best[0]:
                best = (sol.cost, sol.x, kind)
    cam = _unpack(best[1], w, h, best[2])
    r = cam.field_to_image(full[:, 2:4]) - full[:, 0:2]
    cam.rms_px = float(np.sqrt(np.mean(np.sum(r ** 2, axis=1))))
    return cam


# ---------------------------------------------------------------------- modelo plano genérico
@dataclass
class PlanarWarp:
    """Imagen ya rectificada (o cámara desconocida): homografía campo->imagen + corrección radial con centro libre.
    u' = H·P;  n = ((u'-cx)/w, (v'-cy)/w);  u = u' + (u'-cx)·(k1 r² + k2 r⁴)   (ídem v)."""
    w: int
    h: int
    H: list
    k1: float = 0.0
    k2: float = 0.0
    cx: float = 0.0
    cy: float = 0.0
    rms_px: float = float("nan")

    def to_dict(self):
        d = asdict(self); d["H"] = np.asarray(self.H, float).tolist(); return d

    def field_to_image(self, XY, Z=0.0):
        XY = np.atleast_2d(np.asarray(XY, float))
        q = np.c_[XY, np.ones(len(XY))] @ np.asarray(self.H, float).T
        q = q[:, :2] / q[:, 2:3]
        d = q - [self.cx, self.cy]; r2 = np.sum((d / self.w) ** 2, axis=1)
        return q + d * (self.k1 * r2 + self.k2 * r2 ** 2)[:, None]

    def image_to_field(self, uv):
        uv = np.atleast_2d(np.asarray(uv, float)); q = uv.copy()
        for _ in range(20):                                   # quitar la corrección radial (punto fijo)
            d = q - [self.cx, self.cy]; r2 = np.sum((d / self.w) ** 2, axis=1)
            q = uv - d * (self.k1 * r2 + self.k2 * r2 ** 2)[:, None]
        p = np.c_[q, np.ones(len(q))] @ np.linalg.inv(np.asarray(self.H, float)).T
        return p[:, :2] / p[:, 2:3]


def _wres(x, pts, w, h, radial):
    Hm = np.r_[x[:8], 1.0].reshape(3, 3)
    m = PlanarWarp(w, h, Hm, *(x[8:12] if radial else (0, 0, w / 2, h / 2)))
    full = ~np.isnan(pts[:, 2:4]).any(axis=1)
    r = []
    if full.any():
        r.append((m.field_to_image(pts[full, 2:4]) - pts[full, 0:2]).ravel())
    lp = pts[~full]
    for p in lp:
        L = np.c_[np.linspace(-3, 108, 300), np.full(300, p[3])] if np.isnan(p[2]) else np.c_[np.full(200, p[2]), np.linspace(-3, 71, 200)]
        r.append([np.min(np.linalg.norm(m.field_to_image(L) - p[0:2], axis=1))])
    if radial:
        r.append([x[8] * 3, x[9] * 3])
    return np.concatenate([np.ravel(v) for v in r])


def fit_planar(points, w, h, radial=True, H0=None) -> PlanarWarp:
    pts = np.asarray(points, float)
    full = pts[~np.isnan(pts[:, 2:4]).any(axis=1)]
    if H0 is None:
        H0, _ = cv2.findHomography(full[:, 2:4], full[:, 0:2], 0)
    H0 = np.asarray(H0, float) / H0[2][2]
    x = H0.ravel()[:8]
    sol = least_squares(_wres, x, args=(pts, w, h, False), method="lm" if len(pts) * 2 >= 8 and np.isnan(pts[:, 2:4]).sum() == 0 else "trf", max_nfev=4000)
    x = sol.x
    if radial:
        x = np.r_[x, 0.0, 0.0, w / 2, h / 2]
        sol = least_squares(_wres, x, args=(pts, w, h, True), method="trf", loss="soft_l1", f_scale=5.0, max_nfev=4000)
        x = sol.x
    m = PlanarWarp(w, h, np.r_[x[:8], 1.0].reshape(3, 3), *(x[8:12] if radial else (0, 0, w / 2, h / 2)))
    r = m.field_to_image(full[:, 2:4]) - full[:, 0:2]
    m.rms_px = float(np.sqrt(np.mean(np.sum(r ** 2, axis=1))))
    return m
