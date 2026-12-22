"""Giro y zoom de cada imagen reconociendo el fondo: una cámara que gira sin moverse ve siempre la misma panorámica.

Unas decenas de imágenes repartidas por el vídeo se casan entre sí y se resuelven juntas (`resuelve`): giro y zoom de cada una
y la curvatura de la lente. Las demás se colocan contra ellas (`coloca`). El error no se acumula fotograma a fotograma como con
el movimiento medido, y no hacen falta las líneas: sirve todo lo que está quieto (árboles, edificios, focos, vallas, césped).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation

MIN_PUNTOS = 25                                      # coincidencias que cuadran para dar por buena una imagen
MIN_FONDO = 100                                         # puntos en común de una imagen con la que más se le parece (mediana)
MAX_LENTE = 0.6
MAX_ERROR = 3.0                                      # px de trabajo


def rotacion(a) -> np.ndarray:
    """Giro, inclinación, alabeo → matriz campo → cámara (la de trajcal.camera_H)."""
    cy, sy, cp, sp, cr, sr = np.cos(a[0]), np.sin(a[0]), np.cos(a[1]), np.sin(a[1]), np.cos(a[2]), np.sin(a[2])
    f = np.array([sy * cp, cy * cp, -sp])
    r0 = np.array([cy, -sy, 0.0])
    r = cr * r0 + sr * np.cross(f, r0)
    return np.stack([r, np.cross(f, r), f])


def angulos(R) -> np.ndarray:
    """Lo contrario de `rotacion`."""
    f = R[2]
    y = np.arctan2(f[0], f[1])
    r0 = np.array([np.cos(y), -np.sin(y), 0.0])
    return np.array([y, -np.arcsin(np.clip(f[2], -1, 1)), np.arctan2(R[0] @ np.cross(f, r0), R[0] @ r0)])


def endereza(p, w, h, k1, lf) -> np.ndarray:
    """Píxeles del vídeo → píxeles de una cámara sin curvatura."""
    x = (np.asarray(p, float) - [w / 2, h / 2])
    r2 = (x ** 2).sum(1, keepdims=True) / np.exp(2 * lf)
    return x * (1 + k1 * r2) + [w / 2, h / 2]


def curva(p, w, h, k1, lf) -> np.ndarray:
    """Lo contrario de `endereza` (por aproximaciones)."""
    y = (np.asarray(p, float) - [w / 2, h / 2])
    x = y.copy()
    for _ in range(12):
        x = y / (1 + k1 * (x ** 2).sum(1, keepdims=True) / np.exp(2 * lf))
    return x + [w / 2, h / 2]


class Vista:
    """Puntos reconocibles de una imagen (fuera de los jugadores y de los rótulos)."""

    def __init__(self, img, ancho, boxes=None, fijo=None):
        k = ancho / img.shape[1]
        g = cv2.cvtColor(cv2.resize(img, (ancho, int(round(img.shape[0] * k))), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        self.h, self.w = g.shape
        m = np.full(g.shape, 255, np.uint8)
        for x1, y1, x2, y2 in ([] if boxes is None else (np.asarray(boxes) * k).astype(int)):
            cv2.rectangle(m, (int(x1) - 4, int(y1) - 6), (int(x2) + 4, int(y2) + 6), 0, -1)
        if fijo is not None:
            m[fijo > 0] = 0
        kp, de = cv2.SIFT_create(nfeatures=1500, contrastThreshold=.02).detectAndCompute(g, m)
        self.p = np.array([q.pt for q in kp], np.float32).reshape(-1, 2)
        de = np.zeros((0, 128), np.float32) if de is None else de
        self.de = np.sqrt(de / np.maximum(de.sum(1, keepdims=True), 1e-6)).astype(np.float32)      # RootSIFT


def _parejas(a: Vista, b: Vista):
    if len(a.p) < 30 or len(b.p) < 30:
        return None
    S = a.de @ b.de.T
    j = S.argmax(1)
    filas = np.arange(len(S))
    s1 = S[filas, j].copy()
    S[filas, j] = -1
    s2 = S.max(1)
    S[filas, j] = s1
    ok = (np.sqrt(np.maximum(2 - 2 * s1, 0)) < .8 * np.sqrt(np.maximum(2 - 2 * s2, 1e-9))) & (S.argmax(0)[j] == filas)
    if ok.sum() < MIN_PUNTOS:
        return None
    p, q = a.p[ok], b.p[j[ok]]
    H, m = cv2.findHomography(p, q, cv2.USAC_MAGSAC, 2.5, maxIters=3000, confidence=.999)
    if H is None or m.sum() < MIN_PUNTOS:
        return None
    m = m.ravel() > 0
    return p[m].astype(float), q[m].astype(float)


def _rayo(p, w, h, k1, lf):
    x = (p - [w / 2, h / 2]) / np.exp(lf)
    return np.c_[x * (1 + k1 * (x ** 2).sum(1, keepdims=True)), np.ones(len(x))]


def _unidad(d):
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def _giro_entre(p, q, w, h, k1, la, lb):
    """Rotación que lleva los rayos de una imagen a los de otra, sin los que no cuadran."""
    A, B = _unidad(_rayo(p, w, h, k1, la)), _unidad(_rayo(q, w, h, k1, lb))
    ok = np.ones(len(A), bool)
    for lim in (.03, .01, .006):
        R = Rotation.align_vectors(B[ok], A[ok])[0]
        e = np.linalg.norm(R.apply(A) - B, axis=1)
        ok = e < max(lim, 1.5 * np.median(e))
    return R, ok


def resuelve(vistas: dict, lf0: float = 6.8, max_socios: int = 8, avisa=None, fija: float = .3, pares: dict | None = None):
    """Resuelve juntas las imágenes de referencia. → dict(R={f: matriz mundo→cámara}, lf={f: log focal}, k1, error_px), o None."""
    fs = sorted(vistas)
    if len(fs) < 3:                                      # vídeo que no se deja leer, o demasiado corto
        return None
    w, h = vistas[fs[0]].w, vistas[fs[0]].h
    combis = [] if pares else [(a, b) for i, a in enumerate(fs) for b in fs[i + 1:]]
    pares = {} if pares is None else pares
    with ThreadPoolExecutor(6) as ex:
        for n, (ab, x) in enumerate(zip(combis, ex.map(lambda c: _parejas(vistas[c[0]], vistas[c[1]]), combis))):
            if x is not None:
                pares[ab] = x
            if avisa and n % 50 == 0:
                avisa(n / len(combis))
    # Con poco fondo cuadra cualquier cosa, hasta una lente imposible. Sin fondo salen unos 30 puntos; en partidos reales, 300 o más.
    puntos = [max([len(x[0]) for ab, x in pares.items() if f in ab], default=0) for f in fs]
    if len(pares) < 3 or np.median(puntos) < MIN_FONDO:
        return None
    # de cada imagen, los socios con más puntos y los que más han girado (son los que fijan focal y lente)
    usa = set()
    for f in fs:
        mios = [ab for ab in pares if f in ab]
        usa |= set(sorted(mios, key=lambda ab: -len(pares[ab][0]))[:max_socios // 2])
        usa |= set(sorted(mios, key=lambda ab: -np.median(np.linalg.norm(pares[ab][0] - pares[ab][1], axis=1)))[:max_socios // 2])
    rg = np.random.default_rng(0)
    P = []
    for a, b in sorted(usa):
        p, q = pares[a, b]
        i = rg.permutation(len(p))[:40]
        P.append((a, b, p[i], q[i]))
    # punto de partida: el árbol de las parejas con más puntos
    quedan, R = set(fs), {}
    grupos = []
    while quedan:
        r0 = max(quedan, key=lambda f: sum(len(pares[ab][0]) for ab in usa if f in ab))
        R0, borde = {r0: Rotation.identity()}, True
        while borde:
            borde = [(len(pares[ab][0]), ab) for ab in usa if (ab[0] in R0) != (ab[1] in R0)]
            if borde:
                a, b = max(borde)[1]
                G, _ = _giro_entre(*pares[a, b], w, h, 0, lf0, lf0)
                if a in R0:
                    R0[b] = G * R0[a]
                else:
                    R0[a] = G.inv() * R0[b]
        grupos.append(R0)
        quedan -= set(R0)
    R = max(grupos, key=len)
    fs = sorted(R)
    if len(fs) < 3:
        return None
    ix = {f: i for i, f in enumerate(fs)}
    P = [x for x in P if x[0] in ix and x[1] in ix]
    ia = np.concatenate([[ix[a]] * len(p) for a, _, p, _ in P])
    ib = np.concatenate([[ix[b]] * len(p) for _, b, p, _ in P])
    pa, pb = np.vstack([x[2] for x in P]), np.vstack([x[3] for x in P])
    n, N = len(fs), len(pa)
    base = Rotation.concatenate([R[f] for f in fs])

    def res(z):
        lf = z[0] + z[2:2 + n]
        G = Rotation.from_rotvec(z[2 + n:].reshape(n, 3)) * base
        xa, xb = (p - [w / 2, h / 2] for p in (pa, pb))
        xa, xb = xa / np.exp(lf[ia])[:, None], xb / np.exp(lf[ib])[:, None]
        xa, xb = (x * (1 + z[1] * (x ** 2).sum(1, keepdims=True)) for x in (xa, xb))
        d = G[ib].apply(G[ia].inv().apply(np.c_[xa, np.ones(N)]))
        e = (d[:, :2] / np.maximum(d[:, 2:], .05) - xb) * np.exp(lf[ib])[:, None]
        return np.r_[e.ravel(), z[2:2 + n] * 3, z[1] * .3, (z[0] + z[2:2 + n].mean() - lf0) * fija, z[2 + n:5 + n] * 1e3]
    J = lil_matrix((2 * N + n + 5, 2 + 4 * n), dtype=int)
    J[:, :2] = 1
    fila = np.arange(N)
    for lado in (ia, ib):
        for e in (0, 1):
            J[2 * fila + e, 2 + lado] = 1
            for c in range(3):
                J[2 * fila + e, 2 + n + 3 * lado + c] = 1
    for i in range(n):
        J[2 * N + i, 2 + i] = 1
    J[2 * N + n + 1, 2:2 + n] = 1
    for c in range(3):
        J[2 * N + n + 2 + c, 2 + n + c] = 1
    z = np.r_[lf0, 0, np.zeros(4 * n)]
    for f_s, vueltas in ((8.0, 30), (1.5, 60)):
        s = least_squares(res, z, loss="soft_l1", f_scale=f_s, jac_sparsity=J, x_scale="jac", max_nfev=vueltas)
        z = s.x
    if abs(z[1]) > MAX_LENTE:
        return None
    e = np.linalg.norm(res(z)[:2 * N].reshape(-1, 2), axis=1)
    G = Rotation.from_rotvec(z[2 + n:].reshape(n, 3)) * base
    mal = {f for f in fs if np.median(e[(ia == ix[f]) | (ib == ix[f])]) > MAX_ERROR}
    return dict(R={f: G[i].as_matrix() for f, i in ix.items() if f not in mal}, lf={f: float(z[0] + z[2 + i]) for f, i in ix.items() if f not in mal},
                k1=float(z[1]), error_px=float(np.median(e)), coste=float(np.sum(np.minimum(e, 3) ** 2) / len(e)), zoom=float(np.std(z[2:2 + n])))


def coloca(vista: Vista, refs: list, vistas: dict, sol: dict):
    """Giro y zoom de una imagen contra las referencias dadas. → (R, log focal, puntos, error px) o None."""
    w, h, k1 = vista.w, vista.h, sol["k1"]
    D, q = [], []
    for g in refs:
        x = _parejas(vistas[g], vista)
        if x is not None:
            D.append(_unidad(_rayo(x[0], w, h, k1, sol["lf"][g])) @ sol["R"][g])
            q.append(x[1])
    if not D:
        return None
    D, q = np.vstack(D), np.vstack(q)
    m = np.mean([sol["lf"][g] for g in refs])
    ok = np.ones(len(q), bool)
    for lim in (.03, .01, .006):
        R0 = Rotation.align_vectors(_unidad(_rayo(q[ok], w, h, k1, m)), D[ok])[0]
        e = np.linalg.norm(R0.apply(D) - _unidad(_rayo(q, w, h, k1, m)), axis=1)
        ok = e < max(lim, 1.5 * np.median(e))

    def res(z):
        d = (Rotation.from_rotvec(z[:3]) * R0).apply(D)
        r = _rayo(q, w, h, k1, z[3])
        return np.r_[((d[:, :2] / np.maximum(d[:, 2:], .05) - r[:, :2]) * np.exp(z[3])).ravel(), (z[3] - m) / max(sol["zoom"], .003) * .5]
    s = least_squares(res, [0, 0, 0, m], loss="soft_l1", f_scale=1.5, x_scale=[.01, .01, .01, .05], max_nfev=40)
    e = np.linalg.norm(res(s.x)[:-1].reshape(-1, 2), axis=1)
    b = e < MAX_ERROR
    if b.sum() < MIN_PUNTOS or b.mean() < .4 or np.ptp(q[b, 0]) < .15 * w:
        return None
    return (Rotation.from_rotvec(s.x[:3]) * R0).as_matrix(), float(s.x[3]), int(b.sum()), float(np.median(e[b]))
