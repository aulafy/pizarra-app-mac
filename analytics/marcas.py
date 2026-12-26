"""Calibración a partir de unas pocas imágenes marcadas, para una cámara que gira y hace zoom SIN cambiar de sitio.

El entrenador marca puntos (o puntos sobre una línea) en 2-4 imágenes. Con eso:
  1. `posicion`: una sola posición de cámara para todas las imágenes marcadas (cámara física: píxel cuadrado, centro óptico
     en el centro de la imagen).
  2. `_crece`: desde cada imagen marcada hacia los dos lados por bloques de unos 10 s. El movimiento de cámara medido se
     desvía poco en ese tiempo y las líneas del césped (con el círculo y las medialunas) lo corrigen antes de seguir.
  3. `_repasa`: varias colocaciones posibles cada pocos fotogramas y el camino que mejor cuadra líneas y movimiento
     (Viterbi). La segunda vez, con el zoom y la inclinación habituales de ESTE vídeo.
  4. Donde las líneas no lo confirman (ventaja sobre el azar baja), hueco: mejor eso que un dato falso.

Medido (research/calibracion-global/LEEME.md): 10 minutos de un partido amateur con dos imágenes marcadas.
Dentro, el campo va con la banda cercana en y = 0 (la cámara mira hacia +y); fuera, como en todo Pizarra.
"""
from __future__ import annotations

import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

from numba import njit                               # lo trae umap-learn (separación de equipos)

from . import refine
from .calib_check import _markings, ventaja_puntos
from .trajcal import camera_H

ANCHO = 960                                          # ancho de trabajo (px)
PASO_S = 0.8                                         # un fotograma clave cada tanto
BLOQUE_S = 10.0
MIN_VENTAJA = 0.15                                   # por debajo, hueco
RES, MARGEN = 0.1, 25.0                              # mapa de distancias a las líneas del campo (m)
ESCALA = [.03, .03, .02, .1]                         # giro, inclinación, alabeo, log(focal)
SIGMA = np.array([.0015, .0015, .002, .004])         # error del movimiento medido entre fotogramas clave
BLANCO = 5.0                                         # cuánto más blanco que el césped de los lados es un trazo pintado
LAZO = .02                                           # lo que cuesta apartarse un sigma


class Campo:
    def __init__(self, pitch):
        refine.use_pitch(pitch)
        self.pitch, self.L, self.W = pitch, float(pitch.length), float(pitch.width)
        marcas = [np.c_[m[:, 0], self.W - m[:, 1]] for m in _markings(pitch, 0.4)]
        self.M = np.vstack(marcas)
        g = np.ones((int((self.W + 2 * MARGEN) / RES), int((self.L + 2 * MARGEN) / RES)), np.uint8)
        for m in marcas:
            cv2.polylines(g, [np.round((m + MARGEN) / RES).astype(np.int32)], False, 0, 1)
        self.D = (cv2.distanceTransform(g, cv2.DIST_L2, 5) * RES).astype(np.float32)


def _nucleos(largo=13, n=12):
    """Por cada orientación: la media a lo largo de medio trazo."""
    K, r = [], largo // 2 + 1
    for i in range(n):
        t = np.pi * i / n
        d = np.array([np.cos(t), np.sin(t)])
        k = np.zeros((2 * r + 1, 2 * r + 1), np.float32)
        a, b = r - d * largo / 2, r + d * largo / 2
        cv2.line(k, tuple(int(v) for v in np.round(a * 16)), tuple(int(v) for v in np.round(b * 16)), 1.0, 1, cv2.LINE_AA, 4)
        K.append((d, np.array([-d[1], d[0]]), k / k.sum()))
    return K


_K = _nucleos()


def _mueve(a, v):
    """a leída en (x + v): desplazamiento entero, repitiendo el borde."""
    dx, dy = int(round(v[0])), int(round(v[1]))
    h, w = a.shape
    p = 24
    return cv2.copyMakeBorder(a, p, p, p, p, cv2.BORDER_REPLICATE)[p + dy:p + dy + h, p + dx:p + dx + w]


def trazos(img, boxes=None) -> np.ndarray:
    """Líneas pintadas, a tamaño de trabajo: su eje, de un píxel. Un trazo claro y recto a lo largo de 25 px con césped a los
    lados: la textura del césped cercano, las barandillas y los rótulos no lo son."""
    h0, w0 = img.shape[:2]
    k = ANCHO / w0
    im = cv2.resize(img, (ANCHO, int(round(h0 * k))), interpolation=cv2.INTER_AREA)
    B, G, R = (im[..., i].astype(np.float32) for i in range(3))
    color = getattr(refine, "LINE_COLOR", "white")
    # césped verde o seco (amarillento: rojo y verde parecidos, poco azul)
    # blanco sobre verde: donde más destaca es en el canal más bajo (una línea amarilla, en el rojo)
    V = np.minimum(np.minimum(B, G), R) if color == "white" else np.minimum(G, R)
    cesped = cv2.morphologyEx(((G > R - 12) & (G > B + 8)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(np.float32)
    zona = cv2.dilate(cv2.resize(refine.pitch_mask(img), (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST), np.ones((9, 9), np.uint8)) > 0
    # una mancha clara de césped sigue siendo verdosa o amarilla; la pintura es blanca: azul que sobra respecto a ese césped
    q = (cesped > 0) & zona
    O = B - float(np.median(B[q] / np.maximum(R[q], 20))) * R if color == "white" and q.sum() > 1000 else None
    mejor, eje, blanco = np.zeros_like(V), np.zeros(V.shape, np.int8), np.zeros_like(V)
    for i, (d, nn, k_) in enumerate(_K):
        v, g = cv2.filter2D(V, -1, k_), cv2.filter2D(cesped, -1, k_)
        c = None if O is None else cv2.filter2D(O, -1, k_)
        # las dos mitades del trazo tienen que ser claras (junto a un jugador o al final de una mancha solo lo es una)
        for o in (4, 9, 14):
            r, ga, gb = None, 0, 0
            for m_ in (-6 * d, 6 * d):
                x = _mueve(v, m_) - np.maximum(_mueve(v, m_ + o * nn), _mueve(v, m_ - o * nn))
                r = x if r is None else np.minimum(r, x)
                ga, gb = ga + _mueve(g, m_ + o * nn) / 2, gb + _mueve(g, m_ - o * nn) / 2
            r = np.where((np.maximum(ga, gb) < .7) | (np.minimum(ga, gb) < .4), 0, r)
            q = r > mejor
            mejor[q], eje[q] = r[q], i
            if c is not None:
                blanco[q] = (c - (_mueve(c, o * nn) + _mueve(c, -o * nn)) / 2)[q]
    ruido = cv2.blur(np.minimum(mejor, 20), (81, 81))
    m = (mejor > np.maximum(7, 2.2 * ruido)) & zona
    # solo la cresta: el máximo a través del trazo
    yy, xx = np.nonzero(m)
    if len(xx):
        nn = np.array([x[1] for x in _K])[eje[yy, xx]]
        ok = np.ones(len(xx), bool)
        for s in (-2, -1, 1, 2):
            y2, x2 = np.round(yy + s * nn[:, 1]).astype(int).clip(0, V.shape[0] - 1), np.round(xx + s * nn[:, 0]).astype(int).clip(0, V.shape[1] - 1)
            ok &= mejor[yy, xx] >= mejor[y2, x2]
        m[:] = False
        m[yy[ok], xx[ok]] = True
    m = m.astype(np.uint8)
    for x1, y1, x2, y2 in ([] if boxes is None else (np.asarray(boxes) * k).astype(int)):
        cv2.rectangle(m, (int(x1) - 3, int(y1) - 3), (int(x2) + 3, int(y2) + 3), 0, -1)
    n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(m, np.ones((3, 3), np.uint8)), connectivity=8)
    largo = np.hypot(st[:, 2], st[:, 3])
    fuerza = np.bincount(lab[m > 0], mejor[m > 0], n) / np.bincount(lab[m > 0], minlength=n).clip(1)
    ok = (largo >= 30) & (largo * fuerza >= 600)             # corta y floja: textura del césped
    if O is not None:
        ok &= np.bincount(lab[m > 0], blanco[m > 0], n) / np.bincount(lab[m > 0], minlength=n).clip(1) >= BLANCO
    ok[0] = False
    return (m * ok[lab]).astype(np.uint8)


class Foto:
    """Líneas de un fotograma. La máscara va empaquetada (un partido son miles): el mapa de distancias se rehace al usarlo."""
    _cache: OrderedDict = OrderedDict()
    _llave = threading.Lock()

    def __init__(self, mask):
        self.h, self.w = mask.shape
        self.pon(mask)

    def pon(self, mask):
        self._bits = np.packbits(mask)
        with Foto._llave:
            Foto._cache.pop(id(self), None)
        y, x = np.nonzero(mask)
        r = np.random.default_rng(0)
        i = r.permutation(len(x))
        x, y = x[i], y[i]
        _, u = np.unique((y // 8) * 1000 + x // 8, return_index=True)      # un punto por casilla: una línea no tapa a otra
        u = r.permutation(u)[:250]
        self.px = np.c_[x[u], y[u]].astype(float)

    @property
    def mask(self):
        return np.unpackbits(self._bits, count=self.h * self.w).reshape(self.h, self.w)

    @property
    def d(self):
        with Foto._llave:
            v = Foto._cache.get(id(self))
            if v is not None:
                Foto._cache.move_to_end(id(self))
                return v
        m = self.mask
        v = (np.minimum(cv2.distanceTransform(1 - m, cv2.DIST_L2, 5), 60) if m.any() else np.full(m.shape, 60)).astype(np.float32)
        with Foto._llave:
            Foto._cache[id(self)] = v
            while len(Foto._cache) > 80:
                Foto._cache.popitem(last=False)
        return v


@njit(nogil=True)
def _camara(c, w, h):
    """trajcal.camera_H, compilada."""
    cy, sy, cp, sp = np.cos(c[3]), np.sin(c[3]), np.cos(c[4]), np.sin(c[4])
    cr, sr, f = np.cos(c[5]), np.sin(c[5]), np.exp(c[6])
    fx, fy, fz = sy * cp, cy * cp, -sp
    # derecha0 = (cy, -sy, 0); abajo0 = frente x derecha0
    dx, dy, dz = fz * sy, fz * cy, -fx * sy - fy * cy
    rx, ry, rz = cr * cy + sr * dx, -cr * sy + sr * dy, sr * dz
    ax, ay, az = fy * rz - fz * ry, fz * rx - fx * rz, fx * ry - fy * rx
    R = np.array([[rx, ry, rz], [ax, ay, az], [fx, fy, fz]])
    H = np.empty((3, 3))
    for i in range(3):
        t = -(R[i, 0] * c[0] + R[i, 1] * c[1] + R[i, 2] * c[2])
        H[i, 0], H[i, 1], H[i, 2] = R[i, 0], R[i, 1], t
    for j in range(3):
        H[0, j] = f * H[0, j] + w / 2 * H[2, j]
        H[1, j] = f * H[1, j] + h / 2 * H[2, j]
    return H / np.sqrt((H ** 2).sum())


@njit(nogil=True)
def _nucleo(H, Hi, det, M, d, px, D, L, W, T, res, margen, r):
    """Lo dibujado cae sobre línea y cada línea vista tiene explicación; ambos en píxeles, recortados a T.
    Rellena r y devuelve cuántos puntos del campo se ven."""
    h, w = d.shape
    n, m, vis = len(M), len(px), 0
    for i in range(n):
        x, y = M[i, 0], M[i, 1]
        r[i] = 0.0
        z = H[2, 0] * x + H[2, 1] * y + H[2, 2]
        if z <= 1e-9:
            continue
        u, v = (H[0, 0] * x + H[0, 1] * y + H[0, 2]) / z, (H[1, 0] * x + H[1, 1] * y + H[1, 2]) / z
        if not (0 <= u < w - 1 and .05 * h <= v < h - 1):
            continue
        vis += 1
        a, b = int(u), int(v)
        fu, fv = u - a, v - b
        e = (d[b, a] * (1 - fu) + d[b, a + 1] * fu) * (1 - fv) + (d[b + 1, a] * (1 - fu) + d[b + 1, a + 1] * fu) * fv
        r[i] = min(e, T) / T
    k = 1 / np.sqrt(max(vis, 60))
    for i in range(n):
        r[i] *= k
    hh, ww = D.shape
    k = 1 / np.sqrt(max(m, 60))
    for i in range(m):
        x, y = px[i, 0], px[i, 1]
        z = Hi[2, 0] * x + Hi[2, 1] * y + Hi[2, 2]
        if abs(z) < 1e-12:
            z = 1e-12
        u, v = (Hi[0, 0] * x + Hi[0, 1] * y + Hi[0, 2]) / z, (Hi[1, 0] * x + Hi[1, 1] * y + Hi[1, 2]) / z
        if not (-margen + 1 <= u <= L + margen - 1 and -margen + 1 <= v <= W + margen - 1):
            r[n + i] = k
            continue
        u, v = (u + margen) / res, (v + margen) / res
        a, b = min(int(u), ww - 2), min(int(v), hh - 2)
        fu, fv = u - a, v - b
        e = (D[b, a] * (1 - fu) + D[b, a + 1] * fu) * (1 - fv) + (D[b + 1, a] * (1 - fu) + D[b + 1, a + 1] * fu) * fv
        r[n + i] = min(e * np.sqrt(abs(z) ** 3 / det), T) / T * k
    return vis


@njit(nogil=True)
def _res(c, M, d, px, D, L, W, T, r):
    H = _camara(c, d.shape[1], d.shape[0])
    Hi = np.linalg.inv(H)
    return _nucleo(H, Hi, max(abs(np.linalg.det(Hi)), 1e-30), M, d, px, D, L, W, T, RES, MARGEN, r)


@njit(nogil=True)
def _coste_nb(c, M, d, px, D, L, W, T):
    r = np.empty(len(M) + len(px))
    n = _res(c, M, d, px, D, L, W, T, r)
    return (r ** 2).sum() if n >= 60 else 9.0


@njit(nogil=True)
def _malla(c, X, w, h, q):
    H = _camara(c, w, h)
    for i in range(len(X)):
        z = H[2, 0] * X[i, 0] + H[2, 1] * X[i, 1] + H[2, 2]
        z = z if abs(z) > 1e-12 else 1e-12
        q[2 * i] = (H[0, 0] * X[i, 0] + H[0, 1] * X[i, 1] + H[0, 2]) / z
        q[2 * i + 1] = (H[1, 0] * X[i, 0] + H[1, 1] * X[i, 1] + H[1, 2]) / z


PASOS = np.array([4e-4, 4e-4, 6e-4, 2e-3])


@njit(nogil=True)
def _gira_nb(C, a0, M, d, px, D, L, W, T, X, p, peso, lineas, vueltas):
    """Levenberg-Marquardt sobre giro, inclinación, alabeo y zoom: líneas (si `lineas`) + no apartarse de la malla `p`."""
    n1 = len(M) + len(px) if lineas else 0
    n = n1 + len(p)
    w, h = d.shape[1], d.shape[0]
    c = np.empty(7)
    c[:3] = C

    def todo(a, r):
        c[3:] = a
        if n1:
            _res(c, M, d, px, D, L, W, T, r[:n1])
        _malla(c, X, w, h, r[n1:])
        r[n1:] = (r[n1:] - p) * peso
    a, r, r1, r2, J = a0.copy(), np.empty(n), np.empty(n), np.empty(n), np.empty((n, 4))
    todo(a, r)
    e, lam = (r ** 2).sum(), 1e-3
    for _ in range(vueltas):
        for k in range(4):
            b = a.copy(); b[k] += PASOS[k]; todo(b, r1)
            b[k] -= 2 * PASOS[k]; todo(b, r2)
            J[:, k] = (r1 - r2) / (2 * PASOS[k])
        A, g, bien = J.T @ J, J.T @ r, False
        for _ in range(6):
            B = A.copy()
            for k in range(4):
                B[k, k] += lam * A[k, k] + 1e-9
            b = a - np.linalg.solve(B, g)
            todo(b, r1)
            e1 = (r1 ** 2).sum()
            if e1 < e:
                bien = True
                break
            lam *= 6
        if not bien:
            break
        fin = e - e1 < 1e-6 * e
        a, e, lam = b, e1, max(lam / 6, 1e-7)
        r[:] = r1
        if fin:
            break
    return a


def _residuos(c, foto, campo, T):
    r = np.empty(len(campo.M) + len(foto.px))
    return r, _res(c, campo.M, foto.d, foto.px, campo.D, campo.L, campo.W, float(T), r)


def _coste(c, foto, campo, T=8):
    return float(_coste_nb(c, campo.M, foto.d, foto.px, campo.D, campo.L, campo.W, float(T)))


def _rejilla(w, h):
    gx, gy = np.meshgrid(np.linspace(.05, .95, 6) * w, np.linspace(.25, .95, 4) * h)
    return np.c_[gx.ravel(), gy.ravel(), np.ones(24)]


def _en_campo(H, p):
    X = p @ np.linalg.inv(H).T
    return np.ascontiguousarray(X[:, :2] / X[:, 2:])


NADA = np.zeros((0, 2))


def _lleva(C, a, M, foto):
    """Ángulos tras el movimiento M (a tamaño de trabajo): misma posición, otro giro y zoom."""
    p = _rejilla(foto.w, foto.h)
    X = _en_campo(M @ _camara(np.r_[C, a], foto.w, foto.h), p)
    return _gira_nb(C, np.asarray(a, float), NADA, np.zeros((foto.h, foto.w), np.float32), NADA, np.zeros((2, 2), np.float32), 1., 1., 1., X,
                    np.ascontiguousarray(p[:, :2]).ravel(), .1, False, 30)


def _gira(C, a, foto, campo, T, peso=0.0, n=15):
    """Afina giro, inclinación, alabeo y zoom con las líneas. `peso`: lo que cuesta, por píxel, apartarse de `a`."""
    p = _rejilla(foto.w, foto.h)
    X = _en_campo(_camara(np.r_[C, a], foto.w, foto.h), p)
    return _gira_nb(np.asarray(C, float), np.asarray(a, float), campo.M, foto.d, foto.px, campo.D, campo.L, campo.W, float(T), X,
                    np.ascontiguousarray(p[:, :2]).ravel(), peso / np.sqrt(24), True, n)


def _error_clic(p, i, j, a, hh, W):
    """Error de un clic, en píxeles de trabajo."""
    H = camera_H(np.r_[p[:3], p[3 + 4 * i:7 + 4 * i]], ANCHO, hh)
    u, v, x, y = a[j]
    if np.isfinite(x) and np.isfinite(y):
        q = H @ np.array([x, W - y, 1])
        return float(np.hypot(*(q[:2] / q[2] - [u, v]))) if q[2] > 1e-9 else 1e3
    li = np.linalg.inv(H).T @ (np.array([1, 0, -x]) if np.isfinite(x) else np.array([0, 1, y - W]))
    return float(abs(li @ [u, v, 1]) / max(np.hypot(*li[:2]), 1e-12))


def posicion(marcas: dict, w: float, h: float, L: float, W: float, malos: list | None = None):
    """{fotograma: [(u, v, x, y)]} (NaN en la coordenada que no se sabe) → (rms en px de trabajo, {fotograma: cámara})
    con UNA posición para todas, o None. En `malos` deja los clics apartados: (fotograma, clic, error en px de vídeo). Unidades de trabajo: imagen de ANCHO px."""
    k = w / ANCHO
    hh = h / k
    fs = sorted(marcas)
    A = {f: np.array(marcas[f], float) * [1 / k, 1 / k, 1, 1] for f in fs}

    def r(p, propio=True):
        out = []
        for i, f in enumerate(fs):
            a, c = A[f], np.r_[p[:3], p[3 + 4 * i:7 + 4 * i]]
            H = camera_H(c, ANCHO, hh)
            x, y = a[:, 2], W - a[:, 3]
            full = np.isfinite(x) & np.isfinite(y)
            q = np.c_[x[full], y[full], np.ones(full.sum())] @ H.T
            out.append((q[:, :2] / np.where(np.abs(q[:, 2:]) < 1e-9, 1e-9, q[:, 2:]) - a[full, :2]).ravel())
            Hi = np.linalg.inv(H)
            for u, v, xx, yy in np.c_[a[~full, :2], x[~full], y[~full]]:
                li = Hi.T @ (np.array([1, 0, -xx]) if np.isfinite(xx) else np.array([0, 1, -yy]))
                out.append([(li @ [u, v, 1]) / max(np.hypot(*li[:2]), 1e-12)])
            if propio:
                out.append([c[5] * 30, (c[6] - np.log(1300)) * .5])
        return np.concatenate(out)
    best = None
    for cx in (.25, .5, .75):
        for Y, z in ((-6, 4), (-15, 8), (-35, 18), (-60, 35)):
            for lf in np.log([700, 1500]):
                p = [cx * L, Y, z]
                for f in fs:
                    xs = A[f][:, 2]
                    tx = np.nanmean(xs) if np.isfinite(xs).any() else L / 2
                    p += [np.arctan2(tx - cx * L, W / 2 - Y), np.arctan2(z, np.hypot(tx - cx * L, W / 2 - Y)), 0, lf]
                try:
                    s = least_squares(r, p, x_scale=np.r_[[3, 3, 3], np.tile(ESCALA, len(fs))], loss="soft_l1", f_scale=3, max_nfev=150)
                except (np.linalg.LinAlgError, ValueError):
                    continue
                if s.x[2] > 1 and (best is None or s.cost < best.cost):
                    best = s
    if best is None:
        return None
    # un clic en el punto equivocado (una esquina tapada, dos líneas confundidas) se aparta y se avisa: no puede torcer la cámara
    malos = malos if malos is not None else []
    peor = max(((_error_clic(best.x, i, j, A[f], hh, W), f, j) for i, f in enumerate(fs) for j in range(len(A[f]))), key=lambda t: t[0])
    todos = [_error_clic(best.x, i, j, A[f], hh, W) for i, f in enumerate(fs) for j in range(len(A[f]))]
    e_px, f, j = peor
    quedan = int(np.isfinite(np.delete(A[f][:, 2:], j, 0)).sum())
    if e_px > 12 and e_px > 4 * np.median(todos) and quedan >= 5 and len(malos) < max(1, len(todos) // 6):
        u = marcas[f][j]
        malos.append((f, tuple(u), round(e_px * k)))
        return posicion({g: [q for i, q in enumerate(marcas[g]) if (g, i) != (f, j)] for g in fs}, w, h, L, W, malos)
    e = r(best.x, False)
    return float(np.sqrt(np.mean(e ** 2))), {f: np.r_[best.x[:3], best.x[3 + 4 * i:7 + 4 * i]] for i, f in enumerate(fs)}


class Flujo:
    """Movimiento de cámara acumulado; `entre(a, b)` lleva píxeles de a a b (tamaño de trabajo), o None si hay un corte."""

    def __init__(self, frames, M, ok, ancho_video):
        self.i = {int(f): k for k, f in enumerate(frames)}
        self.frames = np.asarray(frames, int)
        k = ANCHO / ancho_video
        S, Si = np.diag([k, k, 1]), np.diag([1 / k, 1 / k, 1])
        self.seg = np.cumsum(~np.asarray(ok, bool))
        self.C = np.zeros((len(M), 3, 3))
        for t in range(len(M)):
            self.C[t] = np.eye(3) if t == 0 or not ok[t] else S @ M[t] @ Si @ self.C[t - 1]
            self.C[t] /= self.C[t][2, 2]

    def entre(self, a, b):
        i, j = self.i[a], self.i[b]
        if self.seg[i] != self.seg[j]:
            return None
        T = self.C[j] @ np.linalg.inv(self.C[i])
        return T / T[2, 2]


def _ajusta_bloque(C, fs, F, f0, a0, flujo, campo, ref, Ts):
    """Un bloque entero a la vez: ángulos de cada fotograma atados por el movimiento medido, el de partida y las líneas."""
    i0, n = fs.index(f0), len(fs)
    X, rotos = np.zeros((n, 4)), set()
    X[i0] = a0
    for orden in (range(i0 + 1, n), range(i0 - 1, -1, -1)):
        g = i0
        for i in orden:
            M = flujo.entre(fs[g], fs[i])
            if M is None:
                M = np.eye(3)
                rotos.add(max(g, i))
            X[i] = _lleva(C, X[g], M, F[fs[i]])
            g = i
    D = np.diff(X, axis=0)
    w = np.array([.1 if i + 1 in rotos else 1. for i in range(n - 1)])[:, None] * LAZO ** .5 / SIGMA
    # el alabeo de un trípode torcido cambia con el giro; inclinación y zoom, cerca de lo visto en las marcas
    recta = np.polyfit(ref[:, 0], ref[:, 2], 1) if len(ref) > 1 and np.ptp(ref[:, 0]) > .2 else np.array([0, ref[:, 2].mean()])
    m0, dif = ref.mean(0), np.array([4e-4, 4e-4, 6e-4, 2e-3])
    q0 = (.1 / SIGMA) ** 2

    def lin(i, x, T):
        return np.r_[_residuos(np.r_[C, x], F[fs[i]], campo, T)[0],
                     0, (x[1] - m0[1]) * 3, (x[2] - np.polyval(recta, x[0])) * 15, (x[3] - m0[3]) * 1.2]

    def total(X, L):
        d = ((np.diff(X, axis=0) - D) * w).ravel()
        return sum(l @ l for l in L) + 2 * np.sum(np.sqrt(1 + d ** 2) - 1) + ((X[i0] - a0) ** 2) @ q0
    lam, N = 1e-2, 4 * n
    for T in Ts:
        L = [lin(i, X[i], T) for i in range(n)]
        filas, cols, vals, g = [], [], [], np.zeros(N)

        def pon(i, j, B):
            ii, jj = np.meshgrid(range(4 * i, 4 * i + 4), range(4 * j, 4 * j + 4), indexing="ij")
            filas.append(ii.ravel()); cols.append(jj.ravel()); vals.append(B.ravel())
        for i in range(n):
            J = np.stack([(lin(i, X[i] + dif * e, T) - lin(i, X[i] - dif * e, T)) / (2 * dif[k]) for k, e in enumerate(np.eye(4))], 1)
            pon(i, i, J.T @ J)
            g[4 * i:4 * i + 4] += J.T @ L[i]
        for i in range(n - 1):
            d = (X[i + 1] - X[i] - D[i]) * w[i]
            rb = 1 / np.sqrt(1 + d ** 2)
            B, gg = np.diag(w[i] ** 2 * rb), w[i] * d * rb
            pon(i, i, B); pon(i + 1, i + 1, B); pon(i, i + 1, -B); pon(i + 1, i, -B)
            g[4 * i:4 * i + 4] -= gg
            g[4 * i + 4:4 * i + 8] += gg
        pon(i0, i0, np.diag(q0))
        g[4 * i0:4 * i0 + 4] += q0 * (X[i0] - a0)
        H = coo_matrix((np.concatenate(vals), (np.concatenate(filas), np.concatenate(cols))), shape=(N, N)).tocsc()
        e0 = total(X, L)
        for _ in range(5):
            X2 = X - spsolve(H + coo_matrix((lam * (H.diagonal() + 1), (range(N), range(N))), shape=(N, N)).tocsc(), g).reshape(n, 4)
            if total(X2, [lin(i, X2[i], T) for i in range(n)]) < e0:
                X, lam = X2, max(lam / 4, 1e-5)
                break
            lam *= 8
    return X


def _busca(C, a, foto, campo, n=700, semilla=0):
    """Perdido: busca alrededor con la posición sabida."""
    rg = np.random.default_rng(semilla)
    S = [(_coste(np.r_[C, a], foto, campo, 25), a)]
    for _ in range(n):
        b = a + np.array([rg.uniform(-.2, .2), rg.uniform(-.04, .04), rg.uniform(-.02, .02), rg.uniform(-.15, .15)])
        S.append((_coste(np.r_[C, b], foto, campo, 25), b))
    S.sort(key=lambda x: x[0])
    k0 = _coste(np.r_[C, a], foto, campo)
    R = [(k0, a)]
    for _, b in S[:6]:
        for T in (20, 8, 5):
            b = _gira(C, b, foto, campo, T)
        R.append((_coste(np.r_[C, b], foto, campo), b))
    k, b = min(R, key=lambda x: x[0])
    return (k, b) if k < k0 - .1 else (k0, a)


def _crece(C, fs, F, sem, flujo, campo, bloque, avisa):
    ref = np.array(list(sem.values()))
    base = float(np.median([_coste(np.r_[C, a], F[f], campo) for f, a in sem.items()]))
    total = 2 * len(sem) * max(1, len(fs) // bloque)
    hechos = [0]

    def rama(arg):
        m, d = arg
        i, a, v = fs.index(m), sem[m], {}
        while 0 <= i + d < len(fs):
            j = max(0, min(len(fs) - 1, i + d * bloque))
            tr = fs[min(i, j):max(i, j) + 1]
            X = _ajusta_bloque(C, tr, F, fs[i], a, flujo, campo, ref, (60, 60, 35, 35, 20, 20, 10, 10, 6, 5))
            ks = np.array([_coste(np.r_[C, x], F[f], campo) for f, x in zip(tr, X)])
            lejos = np.arange(len(tr) // 2, len(tr)) if d > 0 else np.arange(0, len(tr) // 2 + 1)
            if np.median(ks[lejos]) > base + .25:            # perdido: buscar en el que más líneas enseña y rehacer
                p = max(lejos, key=lambda q: len(F[tr[q]].px))
                k, b = _busca(C, X[p], F[tr[p]], campo, semilla=tr[p])
                if k < ks[p] - .1:
                    X2 = _ajusta_bloque(C, tr, F, tr[p], b, flujo, campo, ref, (20, 20, 10, 10, 6, 5))
                    k2 = np.array([_coste(np.r_[C, x], F[f], campo) for f, x in zip(tr, X2)])
                    if np.median(k2[lejos]) < np.median(ks[lejos]) - .05:
                        X, ks = X2, k2
            for f, x, k in zip(tr, X, ks):
                if f != fs[i] or f not in v:
                    v[f] = (k, x)
            a, i = v[fs[j]][1], j
            hechos[0] += 1
            avisa(.75 * min(1, hechos[0] / total))
        return m, v
    caminos = {m: {m: (_coste(np.r_[C, a], F[m], campo), a)} for m, a in sem.items()}
    with ThreadPoolExecutor(4) as ex:
        for m, v in ex.map(rama, [(m, d) for m in sem for d in (1, -1)]):
            caminos[m].update({f: x for f, x in v.items() if f != m})
    best = {}
    for i, f in enumerate(fs):                               # donde llegan varios caminos, el que mejor encaja alrededor
        e = fs[max(0, i - 4):i + 5]
        o = [(np.mean([v[g][0] for g in e if g in v]), v[f][1]) for v in caminos.values() if f in v]
        best[f] = min(o, key=lambda x: x[0])
    return best


def _candidatos(C, a, foto, campo, semilla, habitual):
    """Colocaciones posibles que explican las líneas; la de partida siempre entra."""
    rg, S = np.random.default_rng(semilla), []
    for _ in range(350):
        S.append(a + np.array([rg.uniform(-.16, .16), rg.uniform(-.03, .03), rg.uniform(-.012, .012), rg.uniform(-.12, .12)]))
    if habitual is not None:
        m, sd = habitual
        for _ in range(350):
            S.append(np.array([a[0] + rg.uniform(-.16, .16), m[1] + rg.normal(0, sd[1]), a[2] + rg.uniform(-.012, .012), m[3] + rg.normal(0, sd[3])]))
    S = sorted(((_coste(np.r_[C, b], foto, campo, 20), i) for i, b in enumerate(S)))[:5], S
    o = [(_coste(np.r_[C, a], foto, campo), a)]
    for _, i in S[0]:
        b = S[1][i]
        for T in (18, 7):
            b = _gira(C, b, foto, campo, T, n=8)
        if all(np.abs((b - x) / [.004, .004, .01, .02]).max() > 1 for _, x in o):
            o.append((_coste(np.r_[C, b], foto, campo), b))
    return o


def _repasa(C, fs, F, best, sem, flujo, campo, aprende, avisa, paso=3):
    ks = sorted(set(fs[::paso]) | set(sem))
    m0, sd, hab = np.mean(list(sem.values()), 0), np.array([1, .03, 1, .1]), None
    if aprende:                                              # lo habitual, de los fotogramas que mejor encajan
        k = np.array([best[f][0] for f in fs])
        A = np.array([best[f][1] for f in fs])[k <= np.percentile(k, 40)]
        m0 = np.median(A, 0)
        sd = np.clip(2.2 * np.median(np.abs(A - m0), 0), [1, .012, .01, .025], [1, .05, 1, .3])
        hab = (m0, sd)
    O = []
    with ThreadPoolExecutor(6) as ex:
        for i, o in enumerate(ex.map(lambda f: [(0., sem[f])] if f in sem else _candidatos(C, best[f][1], F[f], campo, f, hab), ks)):
            O.append(o)
            avisa((i + 1) / len(ks))

    def previo(a):
        return .125 * min(((a[1] - m0[1]) / sd[1]) ** 2 + ((a[3] - m0[3]) / sd[3]) ** 2, 9)
    V, atras = [k + previo(a) for k, a in O[0]], []
    for t in range(1, len(ks)):
        M = flujo.entre(ks[t - 1], ks[t])
        roto = M is None
        lleg = [_lleva(C, a, np.eye(3) if roto else M, F[ks[t]]) for _, a in O[t - 1]]
        nuevo, b = [], []
        for k, a in O[t]:
            tr = [V[i] + (.02 if roto else .175) * min(np.sum(((a - x) / [.006, .006, .012, .02]) ** 2), 6) for i, x in enumerate(lleg)]
            i = int(np.argmin(tr))
            nuevo.append(tr[i] + k + previo(a))
            b.append(i)
        V = nuevo
        atras.append(b)
    j = int(np.argmin(V))
    cam = [j]
    for b in atras[::-1]:
        j = b[j]
        cam.append(j)
    fijo = {f: O[t][j][1] for t, (f, j) in enumerate(zip(ks, cam[::-1]))}
    out = {}
    karr = np.array(ks)

    def pule(f):
        if f in fijo:
            a = fijo[f]
        else:                                                # entre dos elegidos: el movimiento desde cada lado, mezclado
            j = int(np.searchsorted(karr, f))
            lados = [int(karr[q]) for q in (j - 1, j) if 0 <= q < len(karr)]
            L = [(abs(f - g), _lleva(C, fijo[g], M, F[f])) for g in lados if (M := flujo.entre(g, f)) is not None]
            if not L:
                L = [(1, fijo[min(lados, key=lambda g: abs(f - g))])]
            a = np.average([x for _, x in L], axis=0, weights=[1 / d for d, _ in L])
        for T in (8, 4):
            a = _gira(C, a, F[f], campo, T, .03, 8)
        return f, (_coste(np.r_[C, a], F[f], campo), a)
    with ThreadPoolExecutor(6) as ex:
        out.update(ex.map(pule, fs))
    return out


def _afina_posicion(C, best, F, campo, n=40):
    """La posición sale de unos pocos clics; las líneas de los fotogramas que mejor encajan la afinan (complemento de Schur:
    los ángulos de cada uno se ajustan a la vez)."""
    fs = sorted(best, key=lambda f: best[f][0])[: max(4, len(best) // 2)]
    fs = sorted(fs, key=lambda f: best[f][1][0])                     # repartidos por el giro, no todos del mismo sitio
    fs = [fs[int(i)] for i in np.unique(np.linspace(0, len(fs) - 1, n).astype(int))]
    A, C0 = {f: best[f][1] for f in fs}, C.copy()
    dc, da, q = np.array([.05, .05, .03]), np.array([4e-4, 4e-4, 6e-4, 2e-3]), np.array([.6, .6, 1.0])

    def res(C, a, f, T):
        return np.r_[_residuos(np.r_[C, a], F[f], campo, T)[0], a[2] * 2]
    for T in (10, 8, 6, 5, 5, 5):
        S, g, piezas, e0 = np.diag(q ** 2), q ** 2 * (C - C0), {}, ((C - C0) * q) @ ((C - C0) * q)
        for f in fs:
            r = res(C, A[f], f, T)
            Ja = np.stack([(res(C, A[f] + da * e, f, T) - res(C, A[f] - da * e, f, T)) / (2 * da[k]) for k, e in enumerate(np.eye(4))], 1)
            Jc = np.stack([(res(C + dc * e, A[f], f, T) - res(C - dc * e, A[f], f, T)) / (2 * dc[k]) for k, e in enumerate(np.eye(3))], 1)
            Hi = np.linalg.inv(Ja.T @ Ja + np.diag(1e-3 * np.diag(Ja.T @ Ja) + 1e-9))
            B = Ja.T @ Jc
            S = S + Jc.T @ Jc - B.T @ Hi @ B
            g = g + Jc.T @ r - B.T @ Hi @ (Ja.T @ r)
            piezas[f], e0 = (Hi, B, Ja.T @ r), e0 + r @ r
        paso = -np.linalg.solve(S + 1e-6 * np.eye(3), g)
        for corte in (1., .4, .15):
            d = np.clip(paso * corte, -1, 1)
            A2 = {f: A[f] - Hi @ (ga + B @ d) for f, (Hi, B, ga) in piezas.items()}
            e = (((C + d - C0) * q) ** 2).sum() + sum((r := res(C + d, A2[f], f, T)) @ r for f in fs)
            if e < e0:
                C, A = C + d, A2
                break
    return C if np.linalg.norm(C - C0) < 4 else C0


def a_homografia(c, campo, w, h):
    """Cámara de trabajo → homografía imagen (px de vídeo) → campo de Pizarra."""
    H = camera_H(np.r_[c[:6], c[6] + np.log(w / ANCHO)], w, h)
    H = np.array([[1, 0, 0], [0, -1, campo.W], [0, 0, 1.0]]) @ np.linalg.inv(H)
    return H / H[2, 2]


def _ventajas(C, best, F, campo):
    def una(f):
        H = camera_H(np.r_[C, best[f][1]], F[f].w, F[f].h)

        def project(P):
            q = np.c_[P[:, 0], campo.W - P[:, 1], np.ones(len(P))] @ H.T
            return q[:, :2] / np.where(q[:, 2] > 1e-9, q[:, 2], np.nan)[:, None]
        y, x = np.nonzero(F[f].mask)
        return f, ventaja_puntos(np.c_[x, y].astype(float), F[f].w, F[f].h, project, campo.pitch)
    with ThreadPoolExecutor(6) as ex:
        return dict(ex.map(una, best))


def _con_pruebas(fs, v, fps):
    """Fotogramas clave confirmados por las líneas: mediana de su entorno (los que no enseñan líneas heredan a ≤ 5 s)."""
    ok = set()
    con = [f for f in fs if v[f] is not None]
    for i, f in enumerate(fs):
        cerca = sorted((g for g in con[max(0, np.searchsorted(con, f) - 2):np.searchsorted(con, f) + 3]), key=lambda g: abs(g - f))[:3]
        cerca = [g for g in cerca if abs(g - f) <= 5 * fps]
        if cerca and np.median([v[g] for g in cerca]) >= MIN_VENTAJA:
            ok.add(f)
    return ok


def _clics_rectos(marcas, k, hh, sol):
    from .panorama import endereza
    out = {}
    for f, p in marcas.items():
        a = np.array(p, float)
        a[:, :2] = endereza(a[:, :2] / k, ANCHO, hh, sol["k1"], sol["lf"][f])
        out[f] = a
    return out


def _situa(clics, sol, hh, L, W, malos):
    """Dónde está la cámara (3) y hacia dónde mira la panorámica (3): seis números para todo el vídeo. → (C, Q, rms px)."""
    from scipy.spatial.transform import Rotation

    from .panorama import angulos, rotacion
    fs = sorted(clics)

    def error(C, Q, f):
        c = np.r_[C, angulos(sol["R"][f] @ Q), sol["lf"][f]]
        H = camera_H(c, ANCHO, hh)
        o = []
        for u, v, x, y in clics[f]:
            if np.isfinite(x) and np.isfinite(y):
                q = H @ np.array([x, W - y, 1])
                o.append(np.clip(q[:2] / q[2] - [u, v], -900, 900) if q[2] > 1e-9 else np.array([900., 900.]))
            else:
                li = np.linalg.inv(H).T @ (np.array([1, 0, -x]) if np.isfinite(x) else np.array([0, 1, y - W]))
                o.append(np.array([np.clip((li @ [u, v, 1]) / max(np.hypot(*li[:2]), 1e-12), -900, 900), 0.]))
        return np.array(o)
    f0 = max(fs, key=lambda f: np.isfinite(clics[f]).sum())
    best = None
    for cx in (.2, .5, .8):
        for Y, z in ((-5, 4), (-15, 8), (-35, 18), (-60, 35)):
            tx = np.nanmean(np.r_[clics[f0][:, 2], np.nan if np.isfinite(clics[f0][:, 2]).any() else L / 2])
            a = [np.arctan2(tx - cx * L, W / 2 - Y), np.arctan2(z, np.hypot(tx - cx * L, W / 2 - Y)), 0]
            Q0 = sol["R"][f0].T @ rotacion(a)

            def r(p):
                Q = Q0 @ Rotation.from_rotvec(p[3:]).as_matrix()
                return np.concatenate([error(p[:3], Q, f).ravel() for f in fs])
            try:
                s = least_squares(r, [cx * L, Y, z, 0, 0, 0], x_scale=[3, 3, 3, .03, .03, .03], loss="soft_l1", f_scale=3, max_nfev=120)
            except (np.linalg.LinAlgError, ValueError):
                continue
            if s.x[2] > 1 and s.x[1] < W and (best is None or s.cost < best[0]):
                best = s.cost, s.x[:3], Q0 @ Rotation.from_rotvec(s.x[3:]).as_matrix()
    if best is None:
        return None
    _, C, Q = best
    e = {(f, j): float(np.hypot(*x)) for f in fs for j, x in enumerate(error(C, Q, f))}
    (f, j), peor = max(e.items(), key=lambda t: t[1])
    if peor > 12 and peor > 2.5 * np.median(list(e.values())) and sum(np.isfinite(c[:, 2:]).sum() for c in clics.values()) - np.isfinite(clics[f][j, 2:]).sum() >= 7 \
            and len(malos) < max(1, len(e) // 6):
        malos.append((f, tuple(clics[f][j]), peor))
        return _situa({g: (np.delete(c, j, 0) if g == f else c) for g, c in clics.items() if g != f or len(c) > 1}, sol, hh, L, W, malos)
    return C, Q, float(np.sqrt(np.mean([x ** 2 for x in e.values()]))), error


def _n_referencias(segundos: float) -> int:
    """Cuántas imágenes de referencia: 48 hasta media hora y, a partir de ahí, una cada 37 s. Con 48 en un partido entero quedan a dos
    minutos una de otra, la luz cambia, no se reconocen entre sí y la solución sale torcida."""
    return int(np.clip(round(segundos / 60 * 1.6), 48, 160))


def _con_panorama(video, marcas, boxes, flujo, pitch, w, h, fps, n_frames, avisa, log, medidas=True, plano_png=None):
    """Cámara que gira sin moverse: el fondo da el giro y el zoom de cada imagen (analytics/panorama.py) y las marcas, con las
    líneas, dónde está. None si el fondo no basta (cámara en mano, cortes de plano)."""
    from . import panorama as pn
    from .plano import Plano
    campo = Campo(pitch)
    arr = np.array([int(f) for f in flujo.frames if f < n_frames])
    if len(arr) < 3:
        return None
    marcas = {int(arr[np.argmin(np.abs(arr - f))]): p for f, p in marcas.items()}
    paso = max(1, round(PASO_S * fps / max(1, np.median(np.diff(arr)))))
    fs = sorted(set(arr[::paso].tolist()) | set(marcas) | {int(arr[-1])})
    refs = set(marcas) | {fs[int(i)] for i in np.linspace(0, len(fs) - 1, min(_n_referencias(n_frames / fps), len(fs)))}
    V, T, cap, cur, quiere = {}, {}, cv2.VideoCapture(str(video)), 0, set(fs)
    k = w / ANCHO
    with ThreadPoolExecutor(4) as ex:
        cola = []
        while cur <= fs[-1] and cap.grab():
            if cur in quiere:
                ok, img = cap.retrieve()
                if ok:
                    cola.append((cur, ex.submit(pn.Vista, img, ANCHO, boxes.get(cur))))
                    if cur in refs:
                        T[cur] = ex.submit(trazos, img, boxes.get(cur))
                    if len(cola) > 12:                       # no llenar la memoria de imágenes sin procesar
                        f, t = cola.pop(0)
                        V[f] = t.result()
                    avisa(.6 * cur / max(1, fs[-1]))
            cur += 1
        V.update({f: t.result() for f, t in cola})
        T = {f: t.result() for f, t in T.items()}
    cap.release()
    fs = [f for f in fs if f in V]
    refs = sorted(refs & set(V))
    pares: dict = {}
    vistas = {f: V[f] for f in refs}
    sol = pn.resuelve(vistas, avisa=lambda x: avisa(.6 + .1 * x), pares=pares)
    if sol is None or len(sol["R"]) < .6 * len(refs) or sol["error_px"] > 1.5:
        log("El fondo no permite seguir la cámara: " + ("sin parecidos" if sol is None else f"{len(sol['R'])} de {len(refs)} imágenes, {sol['error_px']:.1f} px"))
        return None
    hh = V[fs[0]].h
    log(f"Fondo reconocido en {len(sol['R'])} de {len(refs)} imágenes de referencia ({sol['error_px']:.2f} px; lente {sol['k1']:+.2f})")
    marcas = {f: p for f, p in marcas.items() if f in sol["R"]}
    if sum(int(np.isfinite(np.array(p, float)[:, 2:]).sum()) for p in marcas.values()) < 7:
        return None
    T = {f: T[f] for f in sorted(sol["R"])}
    avisa(.75)
    # El fondo solo fija la focal a medias (un 10 % arriba o abajo le da casi igual): deciden las líneas, con las marcas.
    # Las medidas del campo se ajustan también, salvo que el entrenador haya puesto las suyas.
    media, mejor = float(np.mean(list(sol["lf"].values()))), None
    for i, d in enumerate((0., -.07, .07, .14)):
        s_ = sol if d == 0 else pn.resuelve(vistas, lf0=media + d, fija=1e4, pares=pares)
        if s_ is None or s_["coste"] > 1.35 * sol["coste"] or not set(marcas) <= set(s_["R"]):
            continue
        clics, malos = _clics_rectos(marcas, k, hh, s_), []
        r = _situa(clics, s_, hh, campo.L, campo.W, malos)
        if r is None:
            continue
        pl = Plano(T, s_, hh, clics, pitch)
        fijo = pl.ajusta(r[0], r[1], medidas=False)
        libre = pl.ajusta(r[0], r[1]) if medidas else fijo
        e = libre if libre[0] < .96 * fijo[0] else fijo
        if mejor is None or e[0] < mejor[0][0]:
            mejor = e, s_, pl, malos, r[2]
        avisa(.75 + .05 * (i + 1))
    if mejor is None:
        log("Las marcas no cuadran entre sí.")
        return None
    (_, C, Q, dL, dW), sol, pl, malos, rms = mejor
    e_clics = pl.errores(C, Q, dL, dW)
    rms = float(np.median(e_clics)) if len(e_clics) else rms
    if rms > 15:                                             # px de 960
        log("Las marcas no cuadran con el fondo.")
        return None
    campo = pl.campo(dL, dW)
    log(f"Cámara: {np.round([C[0], campo.W - C[1], C[2]], 1)} m; campo de {campo.L:.1f} × {campo.W:.1f} m; las marcas quedan a {rms:.1f} px")

    # el resto de imágenes, contra las referencias
    rs = np.array(sorted(sol["R"]))
    mira = {g: sol["R"][g][2] for g in rs}

    def una(f):
        if f in sol["R"]:
            return f, sol["R"][f], sol["lf"][f]
        cerca = [int(g) for g in rs[np.argsort(np.abs(rs - f))[:2]]]
        x = pn.coloca(V[f], cerca, V, sol)
        if x is None or x[2] < 80:
            y = pn.coloca(V[f], [int(g) for g in rs if g not in cerca][::3], V, sol)
            x = y if x is None or (y is not None and y[2] > x[2]) else x
        return (f, None, None) if x is None else (f, x[0], x[1])
    with ThreadPoolExecutor(6) as ex:
        P = {f: (R, lf) for f, R, lf in ex.map(una, fs) if R is not None}
    avisa(.97)
    if not P:
        return None
    H = {f: a_homografia(np.r_[C, pn.angulos(R @ Q), lf], campo, w, h) for f, (R, lf) in P.items()}
    lf_m = float(np.median([x[1] for x in P.values()]))
    lente = dict(k1=round(sol["k1"], 4), f=round(float(np.exp(lf_m)) * k, 1)) if abs(sol["k1"]) > .01 else None
    if lente:
        H = {f: _a_lente_comun(X, lente, P[f][1] + np.log(k), w, h) for f, X in H.items()}
    Hs = _todos_los_fotogramas(H, set(H), flujo, n_frames, w, h, claves=fs, lente=lente)
    info = dict(method="marcas", track="panorama", anchors=len(marcas), marks_px=round(rms, 1), camera=[round(float(C[0]), 1), round(campo.W - float(C[1]), 1), round(float(C[2]), 1)],
                keyframes=len(fs), confirmed=round(len(P) / len(fs), 3), coverage=round(len(Hs) / max(1, n_frames), 3),
                background_px=round(sol["error_px"], 2))
    if lente:
        info["lens"] = lente
    if dL or dW:
        info["pitch"] = dict(length=round(campo.L, 1), width=round(campo.W, 1))
    if plano_png is not None:
        cv2.imwrite(str(plano_png), pl.dibuja(C, Q, dL, dW)[::-1])      # como en Pizarra: la banda cercana, abajo
    if malos:
        info["bad_marks"] = [dict(frame=int(f), x=round(float(q[0] * k)), y=round(float(q[1] * k)), error_px=round(e * k)) for f, q, e in
                             ((f, pn.curva(np.array([c[:2]]), ANCHO, hh, sol["k1"], sol["lf"][f])[0], e) for f, c, e in malos)]
    avisa(1.0)
    return Hs, info


def _a_lente_comun(H, lente, lf, w, h):
    """La curvatura depende del zoom de cada imagen; se guarda una sola lente para todo el vídeo, y la diferencia va en la homografía."""
    if abs(lf - np.log(lente["f"])) < 5e-4:
        return H
    from .panorama import endereza
    gx, gy = np.meshgrid(np.linspace(.02, .98, 7) * w, np.linspace(.3, .98, 7) * h)
    p = np.c_[gx.ravel(), gy.ravel()]
    A = cv2.findHomography(endereza_px(p, lente, w, h), endereza(p, w, h, lente["k1"], lf), 0)[0]
    X = H @ A
    return X / X[2, 2]


def endereza_px(xy, lente, w, h):
    """Píxeles del vídeo → los de una cámara sin curvatura, que es a los que se aplican las homografías de este módulo."""
    if not lente:
        return xy
    from .panorama import endereza
    return endereza(xy, w, h, lente["k1"], np.log(lente["f"]))


def para_dibujar(Hs, lente, w, h, pitch):
    """Homografías sobre los píxeles reales del vídeo: con lente curva, la que mejor aproxima (para dibujar y comprobar)."""
    if not lente:
        return Hs
    gx, gy = np.meshgrid(np.linspace(.02, .98, 9) * w, np.linspace(.1, .98, 9) * h)
    p = np.c_[gx.ravel(), gy.ravel()]
    q = endereza_px(p, lente, w, h).reshape(-1, 1, 2)
    out = {}
    for f, H in Hs.items():
        X = cv2.perspectiveTransform(q, H).reshape(-1, 2)
        z = np.c_[q[:, 0], np.ones(len(q))] @ H[2]
        ok = np.isfinite(X).all(1) & (np.sign(z) == np.sign(z[-5])) & (X > -8).all(1) & (X[:, 0] < pitch.length + 8) & (X[:, 1] < pitch.width + 8)
        A = cv2.findHomography(X[ok], p[ok], 0)[0] if ok.sum() >= 8 else None
        if A is not None and abs(np.linalg.det(A)) > 1e-12:
            B = np.linalg.inv(A)
            out[f] = B / B[2, 2]
    return out


def calibrar(video, marcas: dict, boxes: dict, flujo: Flujo, pitch, w: int, h: int, fps: float, n_frames: int,
             progreso=None, log=print, medidas: bool = True, plano_png=None) -> tuple[dict, dict] | None:
    """({fotograma: homografía imagen→campo}, informe), o None si las marcas no dan. Si el informe trae «lens», las homografías
    van sobre píxeles sin la curvatura de la lente (`endereza_px`); si trae «pitch», esas son las medidas del campo."""
    avisa = progreso or (lambda x: None)
    r = _con_panorama(video, marcas, boxes, flujo, pitch, w, h, fps, n_frames, avisa, log, medidas, plano_png)
    return r if r else _con_lineas(video, marcas, boxes, flujo, pitch, w, h, fps, n_frames, avisa, log)


def _con_lineas(video, marcas: dict, boxes: dict, flujo: Flujo, pitch, w: int, h: int, fps: float, n_frames: int,
                avisa, log) -> tuple[dict, dict] | None:
    """({fotograma: homografía imagen→campo}, informe), o None si las marcas no dan para situar la cámara."""
    campo = Campo(pitch)
    todos = [int(f) for f in flujo.frames if f < n_frames]
    if len(todos) < 3:
        return None
    # cada marca, en el fotograma medido más cercano
    arr = np.array(todos)
    marcas = {int(arr[np.argmin(np.abs(arr - f))]): p for f, p in marcas.items()}
    ec = {f: int(np.isfinite(np.array(p, float)[:, 2:]).sum()) for f, p in marcas.items()}
    marcas = {f: p for f, p in marcas.items() if ec[f] >= 5}             # giro, inclinación, alabeo y zoom, con algo de margen
    if not marcas or sum(ec[f] for f in marcas) < 9:
        return None
    malos: list = []
    r = posicion(marcas, w, h, campo.L, campo.W, malos)
    if r is None:
        return None
    rms, camaras = r
    log(f"Cámara: {np.round(next(iter(camaras.values()))[:3], 1)} m, error de las marcas {rms:.1f} px")
    if rms > 12:                                             # px de 960: marcas contradictorias o cámara que cambia de sitio
        log("Las marcas no cuadran con una cámara que no cambia de sitio.")
        return None
    # por encima de donde empieza el campo solo hay árboles, coches y público (con margen: la cámara sube y baja)
    hh = int(round(h * ANCHO / w))
    arriba = []
    for c in camaras.values():
        q = np.c_[campo.M, np.ones(len(campo.M))] @ camera_H(c, ANCHO, hh).T
        q = q[q[:, 2] > 1e-9]
        q = q[:, :2] / q[:, 2:]
        arriba.append(q[(q[:, 0] > 0) & (q[:, 0] < ANCHO), 1].min(initial=hh))
    corte = max(0, int(min(arriba) - .1 * hh))
    paso = max(1, round(PASO_S * fps / max(1, np.median(np.diff(arr)))))
    fs = sorted(set(todos[::paso]) | set(marcas) | {todos[-1]})
    F, cap, cur, quiere = {}, cv2.VideoCapture(str(video)), 0, set(fs)
    while cur <= fs[-1] and cap.grab():
        if cur in quiere:
            ok, img = cap.retrieve()
            if ok:
                k_ = trazos(img, boxes.get(cur))
                k_[:corte] = 0
                F[cur] = Foto(k_)
                avisa(.35 * cur / max(1, fs[-1]))
        cur += 1
    cap.release()
    fs = [f for f in fs if f in F]
    if not set(marcas) <= set(fs):
        return None
    # rótulo de la retransmisión: encendido en el mismo píxel casi siempre
    muestra = fs[:: max(1, len(fs) // 200)]
    fijo = np.mean([cv2.dilate(F[f].mask, np.ones((3, 3), np.uint8)) for f in muestra], 0) > .6
    if len(muestra) >= 20 and fijo.any() and fijo.mean() < .02:
        for f in fs:
            F[f].pon(F[f].mask * (1 - fijo.astype(np.uint8)))
    C = next(iter(camaras.values()))[:3]
    sem = {f: _gira(C, c[3:], F[f], campo, 6) for f, c in camaras.items()}
    bloque = max(6, round(BLOQUE_S / PASO_S))
    best = _crece(C, fs, F, sem, flujo, campo, bloque, lambda x: avisa(.35 + .3 * x / .75))
    best = _repasa(C, fs, F, best, sem, flujo, campo, False, lambda x: avisa(.65 + .15 * x))
    C1 = _afina_posicion(C, best, F, campo)
    log(f"Posición afinada con las líneas: se mueve {np.linalg.norm(C1 - C):.2f} m")
    C = C1
    with ThreadPoolExecutor(6) as ex:
        best = dict(ex.map(lambda f: (f, (_coste(np.r_[C, a := _gira(C, best[f][1], F[f], campo, 6, .03, 8)], F[f], campo), a)), fs))
    sem = {f: _gira(C, sem[f], F[f], campo, 6) for f in sem}
    best = _repasa(C, fs, F, best, sem, flujo, campo, True, lambda x: avisa(.8 + .19 * x))
    v = _ventajas(C, best, F, campo)
    ok = _con_pruebas(fs, v, fps)
    Hs = _todos_los_fotogramas({f: a_homografia(np.r_[C, best[f][1]], campo, w, h) for f in fs}, ok, flujo, n_frames, w, h)
    con = [x for x in v.values() if x is not None]
    info = dict(method="marcas", anchors=len(marcas), marks_rms_px=round(rms, 1), camera=[round(float(C[0]), 1), round(campo.W - float(C[1]), 1), round(float(C[2]), 1)],
                keyframes=len(fs), confirmed=round(len(ok) / len(fs), 3), advantage=round(float(np.median(con)), 3) if con else None,
                coverage=round(len(Hs) / max(1, n_frames), 3))
    if malos:
        info["bad_marks"] = [dict(frame=int(f), x=round(float(c[0])), y=round(float(c[1])), error_px=int(e)) for f, c, e in malos]
    # dónde ayudaría más otra imagen: donde la cámara mira más lejos de lo marcado (y no un instante suelto)
    giro = np.array([best[f][1][0] for f in fs])
    lejos = np.min([np.abs(giro - a[0]) for a in sem.values()], 0)
    if np.percentile(lejos, 95) > .45:
        cerca = np.convolve(lejos, np.ones(5) / 5, "same")
        info["next_mark"] = int(fs[int(np.argmin(np.abs(cerca - np.percentile(cerca, 95))))])
    avisa(1.0)
    return Hs, info


def _todos_los_fotogramas(H: dict, ok: set, flujo: Flujo, n_frames: int, w: int, h: int, claves=None, lente=None) -> dict:
    """Entre dos fotogramas clave confirmados, cada uno llevado con el movimiento medido y mezclados por cercanía.
    Con `lente`, las homografías van sobre píxeles enderezados y el movimiento, medido en el vídeo, se pasa a ellos."""
    from .panorama import curva
    fs = sorted(claves or H)
    k = ANCHO / w
    S, Si = np.diag([k, k, 1]), np.diag([1 / k, 1 / k, 1])
    quad = np.float32([[.1 * w, .45 * h], [.9 * w, .45 * h], [.1 * w, .95 * h], [.9 * w, .95 * h]])
    visto = quad if not lente else curva(quad, w, h, lente["k1"], np.log(lente["f"]))
    out = {f: H[f] for f in ok}
    med = flujo.frames
    for a, b in zip(fs[:-1], fs[1:]):
        if a not in ok or b not in ok:
            continue
        for f in range(a + 1, min(b, n_frames)):
            m = int(med[max(0, np.searchsorted(med, f, side="right") - 1)])       # medido uno de cada dos: el anterior
            pts, ws = [], []
            for g in (a, b):
                M = flujo.entre(m, g)
                if M is not None:
                    q = cv2.perspectiveTransform(np.float64(visto).reshape(-1, 1, 2), Si @ M @ S).reshape(-1, 2)
                    q = cv2.perspectiveTransform(endereza_px(q, lente, w, h).reshape(-1, 1, 2), H[g]).reshape(-1, 2)
                    if np.isfinite(q).all():
                        pts.append(q)
                        ws.append(1 / abs(f - g))
            if pts:
                q = np.average(pts, axis=0, weights=ws).astype(np.float32)
                X = cv2.getPerspectiveTransform(quad, q).astype(float)
                out[f] = X / X[2, 2]
    return out
