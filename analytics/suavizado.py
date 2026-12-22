"""Suavizado de posiciones que sabe cuánto vale un píxel en cada sitio.

Con la cámara baja, un píxel a 50 m son unos centímetros de lado y varios decímetros hacia el fondo. Un suavizado igual en
todas las direcciones deja pasar ese temblor, y sumado paso a paso son metros que nadie ha corrido. Aquí cada observación
lleva su incertidumbre (los píxeles del punto de apoyo, llevados al campo con la calibración de ese fotograma) y se busca la
trayectoria que mejor las explica con aceleraciones de futbolista. Un punto muy desviado (el jugador tapado, el recuadro
cortado) pierde peso.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import solveh_banded

PIX = (2.0, 3.0)          # px de un vídeo de 1920: error del punto de apoyo a lo ancho y a lo alto del recuadro
SUELO = 0.05              # m: error mínimo, aunque el píxel valga menos
ACEL = 1.0                # m/s² · √s: cuánto cambia de ritmo un jugador
VUELTAS = 4
CORTE = 2.0               # desviaciones a partir de las que un punto pierde peso


def covarianza(H: np.ndarray, u: np.ndarray, v: np.ndarray, escala: float = 1.0) -> np.ndarray:
    """(n, 3): varianza de x, de y y covarianza, en m², de cada punto de apoyo (u, v) con la homografía imagen → campo."""
    X, Y, Z = (H[i, 0] * u + H[i, 1] * v + H[i, 2] for i in range(3))
    x, y = X / Z, Y / Z
    J = [[(H[0, j] - x * H[2, j]) / Z, (H[1, j] - y * H[2, j]) / Z] for j in (0, 1)]        # por píxel a lo ancho y a lo alto
    s = [(p * escala) ** 2 for p in PIX]
    return np.stack([sum(s[j] * J[j][0] ** 2 for j in (0, 1)) + SUELO ** 2, sum(s[j] * J[j][1] ** 2 for j in (0, 1)) + SUELO ** 2,
                     sum(s[j] * J[j][0] * J[j][1] for j in (0, 1))], 1)


def anota(df, Hs: dict, ancho: float, recta=None):
    """Añade a las detecciones ya situadas la incertidumbre de cada posición (columnas cxx, cyy, cxy)."""
    c = np.full((len(df), 3), np.nan)
    uv = df[["foot_x_px", "foot_y_px"]].to_numpy(float)
    for f, i in df.groupby("frame").indices.items():
        H = Hs.get(int(f))
        if H is not None:
            p = uv[i] if recta is None else recta(uv[i])
            with np.errstate(all="ignore"):
                c[i] = covarianza(np.asarray(H, float), p[:, 0], p[:, 1], ancho / 1920)
    return df.assign(cxx=c[:, 0], cyy=c[:, 1], cxy=c[:, 2])


def suaviza(xy: np.ndarray, cov: np.ndarray, fps: float, acel: float = ACEL) -> np.ndarray:
    """`xy` (n, 2), un fotograma por fila; NaN donde no hay observación. Devuelve la trayectoria en todos los fotogramas."""
    n = len(xy)
    visto = np.isfinite(xy).all(1) & np.isfinite(cov).all(1)
    if n < 3 or visto.sum() < 2:
        return xy
    det = np.maximum(cov[:, 0] * cov[:, 1] - cov[:, 2] ** 2, 1e-12)
    W = np.where(visto[:, None], np.c_[cov[:, 1] / det, cov[:, 0] / det, -cov[:, 2] / det], 0.0)
    z = np.where(visto[:, None], xy, 0.0)
    # penaliza la segunda diferencia: equivale a un filtro de Kalman de velocidad constante, hacia delante y hacia atrás
    lam = fps ** 3 / acel ** 2
    d0, d1, d2 = np.zeros(n), np.zeros(n), np.zeros(n)
    for a, ca in enumerate((1., -2., 1.)):
        d0[a:n - 2 + a] += ca * ca
    d1[0:n - 2] += -2.
    d1[1:n - 1] += -2.
    d2[0:n - 2] += 1.
    A = np.zeros((5, 2 * n))
    A[0, 0::2] = A[0, 1::2] = lam * d0
    A[2, 0::2] = A[2, 1::2] = lam * d1
    A[4, 0::2] = A[4, 1::2] = lam * d2
    p, s = np.ones(n), xy
    for _ in range(VUELTAS):
        B = A.copy()
        B[0, 0::2] += p * W[:, 0] + 1e-9
        B[0, 1::2] += p * W[:, 1] + 1e-9
        B[1, 0::2] += p * W[:, 2]
        b = np.empty(2 * n)
        b[0::2] = p * (W[:, 0] * z[:, 0] + W[:, 2] * z[:, 1])
        b[1::2] = p * (W[:, 2] * z[:, 0] + W[:, 1] * z[:, 1])
        s = solveh_banded(B, b, lower=True, check_finite=False).reshape(n, 2)
        e = s - z
        m = np.sqrt(np.maximum(W[:, 0] * e[:, 0] ** 2 + W[:, 1] * e[:, 1] ** 2 + 2 * W[:, 2] * e[:, 0] * e[:, 1], 0))
        p = np.where(m > CORTE, CORTE / np.maximum(m, 1e-9), 1.0)
    return s
