"""Registro de fotogramas contra anclas calibradas, con afinado local por líneas blancas.

Para un fotograma t sin calibrar y un ancla a con calibración conocida H_a (imagen -> campo):
  1. Emparejar características SIFT del fondo entre t y a (RANSAC) -> G (imagen t -> imagen a).
     El fondo (gradas, vallas, edificios) está lejos y la cámara solo gira y hace zoom desde un punto,
     así que una homografía describe bien el movimiento entre cualquier par de fotogramas.
  2. H_t = H_a @ G.
  3. Afinar H_t para que las líneas del campo caigan sobre los píxeles de línea blanca (ICP local).
  4. Puntuar: fracción de puntos de las líneas del modelo que caen a < 4 px de una línea blanca.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

from .refine import MODEL, line_mask

W, H = 960, 540
MATCH_PX = 4.0


def _sift():
    return cv2.SIFT_create(nfeatures=2500, contrastThreshold=0.02)


def features(img: np.ndarray, boxes=None):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mask = np.full(gray.shape, 255, np.uint8)
    if boxes is not None:
        for x1, y1, x2, y2 in np.asarray(boxes).astype(int):
            cv2.rectangle(mask, (x1 - 6, y1 - 6), (x2 + 6, y2 + 6), 0, -1)
    return _sift().detectAndCompute(gray, mask)


def match(f1, f2, min_inliers: int = 30):
    """Homografía imagen1 -> imagen2 o None."""
    (k1, d1), (k2, d2) = f1, f2
    if d1 is None or d2 is None or len(k1) < 20 or len(k2) < 20:
        return None, 0
    bf = cv2.BFMatcher(cv2.NORM_L2)
    good = [m for m, n in bf.knnMatch(d1, d2, k=2) if m.distance < 0.75 * n.distance]
    if len(good) < min_inliers:
        return None, len(good)
    a = np.float32([k1[m.queryIdx].pt for m in good])
    b = np.float32([k2[m.trainIdx].pt for m in good])
    G, inl = cv2.findHomography(a, b, cv2.RANSAC, 3.0, maxIters=3000)
    if G is None or inl.sum() < min_inliers:
        return None, int(inl.sum()) if inl is not None else 0
    return G, int(inl.sum())


def _proj(Hpi, P):
    q = np.c_[P, np.ones(len(P))] @ Hpi.T
    return q[:, :2] / q[:, 2:3], q[:, 2]


def visible_model(Hfi: np.ndarray, img_wh=(W, H)):
    """Puntos del modelo (metros) que caen dentro de la imagen con la homografía campo->imagen dada."""
    w, h = img_wh
    p, wq = _proj(Hfi, MODEL)
    ref = np.linalg.inv(Hfi) @ np.array([w / 2, h * 0.8, 1.0]); ref /= ref[2]
    s = np.sign((Hfi @ ref)[2])
    ok = (wq * s > 0) & (p[:, 0] > 2) & (p[:, 0] < w - 3) & (p[:, 1] > 2) & (p[:, 1] < h - 3)
    return MODEL[ok], p[ok]


def score(dist: np.ndarray, Hfi: np.ndarray, img_wh=(W, H)):
    """(fracción de puntos visibles del modelo a < MATCH_PX de una línea blanca, nº de puntos visibles)."""
    M, p = visible_model(Hfi, img_wh)
    if len(p) < 40:
        return 0.0, len(p)
    qi = np.clip(np.round(p).astype(int), [0, 0], [img_wh[0] - 1, img_wh[1] - 1])
    return float((dist[qi[:, 1], qi[:, 0]] < MATCH_PX).mean()), len(p)


def refine_local(img: np.ndarray, H_if: np.ndarray, boxes=None, radii=(14, 10, 7, 5, 4), max_shift=45.0):
    """Afina H (imagen -> campo) con ICP local. Devuelve (H, score_antes, score_después, puntos)."""
    lines, _ = line_mask(img, boxes, relaxed=True)
    dist = distance_transform_edt(1 - lines)
    _, iy_ix = distance_transform_edt(1 - lines, return_indices=True)
    iy, ix = iy_ix
    Hfi = np.linalg.inv(H_if)
    s0, n0 = score(dist, Hfi)
    cur = Hfi.copy()
    for r in radii:
        M, p = visible_model(cur)
        if len(p) < 40:
            break
        qi = np.clip(np.round(p).astype(int), [0, 0], [W - 1, H - 1])
        d = dist[qi[:, 1], qi[:, 0]]
        m = d < r
        if m.sum() < 40:
            break
        tgt = np.c_[ix[qi[:, 1], qi[:, 0]], iy[qi[:, 1], qi[:, 0]]].astype(np.float32)
        # corrección en imagen entre los puntos actuales y las líneas más cercanas (acotada)
        G, _ = cv2.findHomography(p[m].astype(np.float32), tgt[m], cv2.RANSAC, max(1.5, r / 3), maxIters=800)
        if G is None:
            break
        cur = G @ cur
        cur /= cur[2, 2]
    corners = np.float32([[0, H * 0.4], [W, H * 0.4], [0, H], [W, H]])
    shift = np.linalg.norm(cv2.perspectiveTransform(corners.reshape(-1, 1, 2), cur @ np.linalg.inv(Hfi)).reshape(-1, 2) - corners, axis=1).max()
    s1, n1 = score(dist, cur)
    if shift > max_shift or s1 < s0:
        return H_if, s0, s0, n0
    Hn = np.linalg.inv(cur)
    return Hn / Hn[2, 2], s0, s1, n1


# ------------------------------------------------------------------ afinado con el círculo central
from scipy.optimize import least_squares  # noqa: E402

_R, _HL, _HW = 9.15, 52.5, 34.0                       # radio del círculo, medio largo, medio ancho (F11)


def _circle_pts(n=120):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.c_[_HL + _R * np.cos(a), _HW + _R * np.sin(a)]


def _center_line_pts(n=60):
    return np.c_[np.full(n, _HL), np.linspace(0, 2 * _HW, n)]


CIRCLE, CLINE = _circle_pts(), _center_line_pts()


def use_pitch(pitch) -> None:
    """Círculo y línea central con las medidas de ESTE campo (fútbol 7/8: círculo de 6 m, otro ancho)."""
    global _R, _HL, _HW, CIRCLE, CLINE
    _R, _HL, _HW = pitch.centre_radius, pitch.length / 2, pitch.width / 2
    CIRCLE, CLINE = _circle_pts(), _center_line_pts()


def _vis(Hfi, P, wh=(W, H), margin=0):
    p, wq = _proj(Hfi, P)
    ref = np.linalg.inv(Hfi) @ np.array([wh[0] / 2, wh[1] * 0.8, 1.0]); ref /= ref[2]
    s = np.sign((Hfi @ ref)[2])
    ok = (wq * s > 0) & (p[:, 0] > -margin) & (p[:, 0] < wh[0] + margin) & (p[:, 1] > -margin) & (p[:, 1] < wh[1] + margin)
    return p, ok


def circle_score(dist, Hfi):
    """Fracción de puntos visibles del círculo central y de la línea central a < 4 px de una línea blanca."""
    out = {}
    for name, P in (("circle", CIRCLE), ("line", CLINE)):
        p, ok = _vis(Hfi, P, margin=-2)
        if ok.sum() < 8:
            out[name] = (None, int(ok.sum())); continue
        qi = np.clip(np.round(p[ok]).astype(int), [0, 0], [W - 1, H - 1])
        out[name] = (float((dist[qi[:, 1], qi[:, 0]] < MATCH_PX).mean()), int(ok.sum()))
    return out


def refine_circle(img: np.ndarray, H_if: np.ndarray, boxes=None, w_circle=1.0, w_line=1.5):
    """Afina H (imagen -> campo) para que el círculo y la línea central encajen con los píxeles de línea.

    Parámetros: 8 correcciones de homografía en la imagen. De grueso a fino (truncamiento 70 -> 30 -> 12 px)
    sobre la transformada de distancia, con pérdida robusta. Devuelve (H, diagnóstico)."""
    lines, _ = line_mask(img, boxes, relaxed=True)
    dist_full = distance_transform_edt(1 - lines).astype(np.float32)
    Hfi0 = np.linalg.inv(H_if)
    P = np.vstack([CIRCLE, CLINE]); wt = np.r_[np.full(len(CIRCLE), w_circle), np.full(len(CLINE), w_line)]
    p0, ok0 = _vis(Hfi0, P, margin=60)
    if ok0.sum() < 40:
        return H_if, dict(reason="poco visible")
    pts, wts = p0[ok0], wt[ok0]
    scale = np.array([60, 60, 60, 60, 60, 60, 1.0, 1.0])  # tamaños típicos de cada parámetro

    def D(x):
        d = x * scale
        return np.array([[1 + d[0] / W, d[1] / W, d[2]], [d[3] / H, 1 + d[4] / H, d[5]], [d[6] / 2e4, d[7] / 2e4, 1.0]])

    def res(x, trunc, dt):
        q = np.c_[pts, np.ones(len(pts))] @ D(x).T
        q = (q[:, :2] / np.clip(q[:, 2:3], 1e-3, None)).astype(np.float32)
        d = cv2.remap(dt, q[:, 0].reshape(1, -1), q[:, 1].reshape(1, -1), cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_CONSTANT, borderValue=trunc).ravel()
        return np.r_[d * np.sqrt(wts), 0.8 * x]

    x = np.zeros(8)
    before = circle_score(dist_full, Hfi0)
    for trunc in (70.0, 30.0, 12.0):
        dt = np.minimum(dist_full, trunc)
        if trunc > 40:
            dt = cv2.GaussianBlur(dt, (0, 0), 6)
        r = least_squares(res, x, args=(trunc, dt), loss="soft_l1", f_scale=trunc / 5, diff_step=1e-2, max_nfev=120)
        x = r.x
    Dm = D(x)
    Hfi1 = Dm @ Hfi0; Hfi1 /= Hfi1[2, 2]
    after = circle_score(dist_full, Hfi1)
    Hn = np.linalg.inv(Hfi1); Hn /= Hn[2, 2]
    return Hn, dict(before=before, after=after)


# ------------------------------------------------------------------ giro puro + zoom (cámara PTZ)
def match_points(f1, f2, min_inliers=30):
    """Pares de puntos coincidentes (imagen1, imagen2) tras RANSAC, o None."""
    (k1, d1), (k2, d2) = f1, f2
    if d1 is None or d2 is None or len(k1) < 20 or len(k2) < 20:
        return None
    bf = cv2.BFMatcher(cv2.NORM_L2)
    good = [m for m, n in bf.knnMatch(d1, d2, k=2) if m.distance < 0.75 * n.distance]
    if len(good) < min_inliers:
        return None
    a = np.float32([k1[m.queryIdx].pt for m in good]); b = np.float32([k2[m.trainIdx].pt for m in good])
    G, inl = cv2.findHomography(a, b, cv2.RANSAC, 3.0, maxIters=3000)
    if G is None or inl.sum() < min_inliers:
        return None
    m = inl.ravel().astype(bool)
    return a[m].astype(np.float64), b[m].astype(np.float64), G


def rotation_zoom_homography(pa, pb, f_b=None):
    """Homografía imagen A -> imagen B de una cámara que solo gira y hace zoom: G = K_b R K_a^-1.

    Ajusta (rvec, f_a, f_b) con las coincidencias; si f_b es conocida, solo (rvec, f_a). Devuelve (G, f_a, f_b, error px)."""
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation
    cx, cy = W / 2.0, H / 2.0

    def unpack(x):
        fa = np.exp(x[3]); fb = np.exp(x[4]) if f_b is None else f_b
        return Rotation.from_rotvec(x[:3]).as_matrix(), fa, fb

    def G_of(x):
        Rm, fa, fb = unpack(x)
        Ka = np.array([[fa, 0, cx], [0, fa, cy], [0, 0, 1.0]]); Kb = np.array([[fb, 0, cx], [0, fb, cy], [0, 0, 1.0]])
        return Kb @ Rm @ np.linalg.inv(Ka)

    def res(x):
        q = np.c_[pa, np.ones(len(pa))] @ G_of(x).T
        q = q[:, :2] / np.clip(q[:, 2:3], 1e-6, None)
        return (q - pb).ravel()

    best = None
    n = len(pa)
    sub = np.random.default_rng(0).choice(n, min(n, 400), replace=False)
    for fa0 in (350, 700, 1200, 2000, 3000):
        for fb0 in ((350, 700, 1200, 2000, 3000) if f_b is None else (f_b,)):
            for yaw in (-0.3, 0.0, 0.3):
                x0 = np.array([0.0, yaw, 0.0, np.log(fa0), np.log(fb0)])
                try:
                    r = least_squares(lambda x: res(x).reshape(-1, 2)[sub].ravel(), x0 if f_b is None else x0[:4],
                                      loss="soft_l1", f_scale=2.0, max_nfev=80) if f_b is None else None
                except Exception:
                    continue
                if r is not None and (best is None or r.cost < best.cost):
                    best = r
    if best is None:
        return None
    r = least_squares(res, best.x, loss="soft_l1", f_scale=2.0, max_nfev=200)
    Rm, fa, fb = unpack(r.x)
    e = np.median(np.linalg.norm(res(r.x).reshape(-1, 2), axis=1))
    G = G_of(r.x)
    return G / G[2, 2], float(fa), float(fb), float(e)
