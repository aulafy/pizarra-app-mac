"""Plano del campo a partir del vídeo: las líneas de muchas imágenes, puestas a la vez en el suelo.

Con el giro de cada imagen ya resuelto (analytics/panorama.py), solo quedan por saber la posición de la cámara y hacia dónde
mira la panorámica (seis números), y las medidas del campo: casi ningún campo amateur mide 105 × 68. Se ajusta en metros sobre
el suelo, no en píxeles: junto a la cámara dos metros son cientos de píxeles, y en la banda lejana, dos o tres.
"""
from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .marcas import ANCHO, MARGEN, RES, Campo
from .panorama import angulos, endereza
from .trajcal import camera_H

MAX_POR_IMAGEN = 500
MAX_IMAGENES = 64                                    # con más, las marcas dejan de pesar frente a las líneas


def _consulta(D, q) -> np.ndarray:
    """D en los puntos q (x, y). Por trozos: cv2.remap no admite más de 32.767 de una vez."""
    q = q.astype(np.float32)
    return np.concatenate([cv2.remap(D, q[i:i + 30000, :1], q[i:i + 30000, 1:], cv2.INTER_LINEAR).ravel() for i in range(0, len(q), 30000)]
                          or [np.zeros(0, np.float32)])


def _repartidas(fs, siempre) -> list:
    """Las imágenes marcadas y, hasta MAX_IMAGENES, otras repartidas por todo el vídeo."""
    otras = [f for f in fs if f not in siempre]
    n = min(len(otras), max(0, MAX_IMAGENES - (len(fs) - len(otras))))
    return sorted(set(f for f in fs if f in siempre) | {otras[int(i)] for i in np.linspace(0, len(otras) - 1, n)}) if n < len(otras) else list(fs)


class Plano:
    def __init__(self, trazos: dict, sol: dict, hh: int, clics: dict, pitch):
        """`trazos`: {imagen: máscara de líneas (tamaño de trabajo, sin enderezar)}; `clics`: {imagen: [(u, v, x, y)]} enderezados."""
        self.sol, self.hh, self.pitch, self.clics = sol, hh, pitch, clics
        self.fs = _repartidas([f for f in sorted(trazos) if f in sol["R"]], set(clics))
        # rótulo de la retransmisión: encendido en el mismo píxel casi siempre, mire donde mire la cámara
        fijo = np.mean([cv2.dilate(trazos[f], np.ones((3, 3), np.uint8)) for f in self.fs], 0) > .6
        if len(self.fs) >= 12 and fijo.any() and fijo.mean() < .02:
            trazos = {f: trazos[f] * (1 - cv2.dilate(fijo.astype(np.uint8), np.ones((3, 3), np.uint8))) for f in self.fs}
        rg = np.random.default_rng(0)
        self.p = {}
        for f in self.fs:
            y, x = np.nonzero(trazos[f])
            i = rg.permutation(len(x))[:MAX_POR_IMAGEN]
            self.p[f] = np.c_[endereza(np.c_[x[i], y[i]], ANCHO, hh, sol["k1"], sol["lf"][f]), np.ones(len(i))]
        self._campos: dict = {}

    def campo(self, dL, dW) -> Campo:
        k = (round(dL, 2), round(dW, 2))
        if k not in self._campos:
            if len(self._campos) > 40:
                self._campos.clear()
            self._campos[k] = Campo(replace(self.pitch, length=self.pitch.length + k[0], width=self.pitch.width + k[1]))
        return self._campos[k]

    def suelo(self, C, Q):
        """Los píxeles de línea en el suelo: (x, y) en metros, metros que ocupa un píxel hacia el fondo, e imagen de cada uno."""
        P, m, n = [], [], []
        for i, f in enumerate(self.fs):
            H = np.linalg.inv(camera_H(np.r_[C, angulos(self.sol["R"][f] @ Q), self.sol["lf"][f]], ANCHO, self.hh))
            q = self.p[f] @ H.T
            s = np.sign((H @ [ANCHO / 2, self.hh, 1])[2])
            z = np.where(q[:, 2] * s > 1e-9, q[:, 2], np.nan)
            xy = q[:, :2] / z[:, None]
            d2 = ((xy - C[:2]) ** 2).sum(1) + C[2] ** 2
            P.append(xy)
            m.append(d2 / (max(C[2], .5) * np.exp(self.sol["lf"][f])))
            n.append(np.full(len(q), i))
        return np.vstack(P), np.concatenate(m), np.concatenate(n)

    def errores(self, C, Q, dL=0., dW=0.) -> np.ndarray:
        """A cuántos píxeles de trabajo queda cada clic."""
        e = np.linalg.norm(self._clics(C, Q, dL, dW).reshape(-1, 2), axis=1)
        return e / np.sqrt(np.maximum(1 - e ** 2 / 100, 1e-3))

    def _clics(self, C, Q, dL, dW):
        o = []
        L, W = self.pitch.length, self.pitch.width
        for f, c in self.clics.items():
            H = camera_H(np.r_[C, angulos(self.sol["R"][f] @ Q), self.sol["lf"][f]], ANCHO, self.hh)
            for u, v, x, y in c:
                # las áreas van con su línea de gol y el círculo con el centro
                X = x + dL * (.5 if abs(x - L / 2) < 10 else 1. if x > L / 2 else 0.)
                Y = y + dW * (1. if y > W - 1.5 else 0. if y < 1.5 else .5)
                if np.isfinite(x) and np.isfinite(y):
                    q = H @ np.array([X, W + dW - Y, 1])
                    e = q[:2] / q[2] - [u, v] if q[2] > 1e-9 else np.array([99., 99.])
                else:
                    li = np.linalg.inv(H).T @ (np.array([1, 0, -X]) if np.isfinite(x) else np.array([0, 1, Y - W - dW]))
                    e = np.array([(li @ [u, v, 1]) / max(np.hypot(*li[:2]), 1e-12), 0])
                o.append(e / np.sqrt(1 + (e @ e) / 100))         # un clic equivocado no puede mandar
        return np.concatenate(o) if o else np.zeros(0)

    def ajusta(self, C, Q, medidas=True, escalas=(4., 2., 1., .5), empieza=(0., 0.), peso_clics=.08):
        """→ (coste, C, Q, dL, dW)."""
        n_im = np.bincount(np.concatenate([np.full(len(self.p[f]), i) for i, f in enumerate(self.fs)]), minlength=len(self.fs))

        def abre(p):
            return C + p[:3], Q @ Rotation.from_rotvec(p[3:6]).as_matrix(), *(p[6:8] if medidas else empieza)

        escala = {}

        def r(p, T):
            Cp, Qp, dL, dW = abre(p)
            if Cp[2] < .8:
                return np.full(self._n, 1.)
            xy, mpp, im = self.suelo(Cp, Qp)
            mpp = escala.setdefault(T, mpp)                  # la del principio de la etapa: si no, bajar la cámara lo perdona todo
            K = self.campo(0, 0) if not medidas and empieza == (0., 0.) else self.campo(dL, dW)
            fuera = ~np.isfinite(xy).all(1) | (xy < -MARGEN + 2).any(1) | (xy[:, 0] > K.L + MARGEN - 2) | (xy[:, 1] > K.W + MARGEN - 2)
            mpp = np.nan_to_num(mpp, nan=1e3, posinf=1e3)
            q = (np.where(fuera[:, None], 0, xy) + MARGEN) / RES
            d = _consulta(K.D, q)
            s = np.hypot(T, 1.5 * mpp)                       # donde un píxel ocupa metros no se puede exigir más
            e = np.where(fuera, 1., d / np.sqrt(d ** 2 + s ** 2)) * np.minimum(1, 3 * T / np.maximum(mpp, 1e-6)) ** .5
            e = e / np.sqrt(np.maximum(n_im[im], 60))
            o = [e, self._clics(Cp, Qp, dL, dW) * peso_clics]
            o.append(np.array([np.log(Cp[2] / C[2]) * 2]))
            if medidas:
                o.append(np.array([dL / 10, dW / 8]) * .2)
            return np.concatenate(o)
        p = np.r_[np.zeros(6), empieza] if medidas else np.zeros(6)
        self._n = sum(len(x) for x in self.p.values()) + 2 * sum(len(c) for c in self.clics.values()) + (3 if medidas else 1)
        esc = np.r_[.3, .3, .1, .004, .004, .004, [.5, .5] if medidas else []]
        paso = np.r_[.02, .02, .01, 2e-4, 2e-4, 2e-4, [.1, .1] if medidas else []]
        for T in escalas:
            escala.clear()

            def J(p, T=T):
                r(p, T)
                return np.stack([(r(p + paso * e, T) - r(p - paso * e, T)) / (2 * paso[i]) for i, e in enumerate(np.eye(len(p)))], 1)
            p = least_squares(r, p, jac=J, args=(T,), x_scale=esc, max_nfev=25).x
        e = r(p, escalas[-1])
        Cp, Qp, dL, dW = abre(p)
        return float(e @ e), Cp, Qp, float(dL), float(dW)

    def dibuja(self, C, Q, dL=0., dW=0., px_m=8, margen=10.) -> np.ndarray:
        """El plano visto desde arriba: en blanco, lo que ve la cámara; en azul, el campo; en rojo, la cámara."""
        K = self.campo(dL, dW)
        A = np.zeros((int((K.W + 2 * margen) * px_m), int((K.L + 2 * margen) * px_m)), np.float32)
        xy, _, im = self.suelo(C, Q)
        for i in range(len(self.fs)):
            q = (xy[(im == i) & np.isfinite(xy).all(1)] + margen) * px_m
            q = q[(q >= 0).all(1) & (q[:, 0] < A.shape[1]) & (q[:, 1] < A.shape[0])].astype(int)
            b = np.zeros_like(A)
            b[q[:, 1], q[:, 0]] = 1
            A += cv2.dilate(b, np.ones((3, 3)))
        o = cv2.merge([np.clip(A / 5 * 255, 0, 255).astype(np.uint8)] * 3)
        for m in K.M:
            cv2.circle(o, tuple(int(v) for v in (m + margen) * px_m), 1, (255, 120, 0), -1)
        cv2.circle(o, tuple(int(v) for v in (C[:2] + margen) * px_m), 6, (0, 0, 255), -1)
        return o
