"""Calibración determinista a partir del círculo central y la línea central.

Se detectan en la imagen (sobre la máscara de líneas finas):
  - la línea central (RANSAC de recta) y
  - la elipse del círculo central (RANSAC de elipse, tras quitar la línea).

Con eso la homografía campo->imagen queda determinada si la cámara tiene píxeles cuadrados y punto principal
en el centro (el modelo de cámara de cualquier móvil). Resolución:

  1. Matriz de la elipse E. Diagonalizando E = V·diag(l1,l2,-l3)·Vt, A = V·diag(1/√l1, 1/√l2, 1/√l3) lleva el
     círculo unidad a la elipse. Toda homografía válida es H = A·M·S, con S = diag(1/R, 1/R, 1) y M una
     transformación de Lorentz (3 grados de libertad: giro φ y desplazamiento del centro dentro del círculo).
  2. La recta central corta la elipse en dos puntos que deben ser las imágenes de (0, ±R): dos restricciones.
  3. Cámara cuadrada de punto principal en el centro: columnas h1, h2 de K⁻¹H ortogonales y de igual norma.
     Con la focal f desconocida, quedan 2 incógnitas (un grado de libertad de M y f) y 2 ecuaciones.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy.optimize import least_squares

W, H = 960, 540
CX, CY = W / 2.0, H / 2.0
R_CIRCLE = 9.15
HALF_L, HALF_W = 52.5, 34.0


def use_pitch(pitch) -> None:
    """Medidas del campo de ESTE partido (círculo, centro y ancho) para resolver la cámara."""
    global R_CIRCLE, HALF_L, HALF_W
    R_CIRCLE, HALF_L, HALF_W = pitch.centre_radius, pitch.length / 2, pitch.width / 2
    from . import register
    register.use_pitch(pitch)
F_PRIOR = (1000.0, 0.9, 0.02)   # focal típica (px a 960 de ancho), desviación en log y peso del prior
MAX_COST = 0.05      # residuo máximo aceptado (con ruido de detección no existe solución exacta)


# ------------------------------------------------------------------ detección
def ransac_line(pts: np.ndarray, rng, iters=1500, tol=2.0):
    """Recta con más apoyo: devuelve (punto, dirección, índices de los inliers)."""
    best = (None, None, np.array([], int))
    n = len(pts)
    if n < 30:
        return best
    for _ in range(iters):
        i, j = rng.choice(n, 2, replace=False)
        d = pts[j] - pts[i]
        nrm = np.hypot(*d)
        if nrm < 80:
            continue
        d = d / nrm
        dist = np.abs((pts[:, 0] - pts[i, 0]) * d[1] - (pts[:, 1] - pts[i, 1]) * d[0])
        inl = np.nonzero(dist < tol)[0]
        if len(inl) > len(best[2]):
            best = (pts[i], d, inl)
    if len(best[2]) < 30:
        return None, None, best[2]
    # refinado por mínimos cuadrados
    seg = pts[best[2]].astype(np.float32)
    vx, vy, x0, y0 = cv2.fitLine(seg, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
    p0, d = np.array([x0, y0]), np.array([vx, vy])
    dist = np.abs((pts[:, 0] - p0[0]) * d[1] - (pts[:, 1] - p0[1]) * d[0])
    return p0, d, np.nonzero(dist < tol)[0]


def ellipse_matrix(el) -> np.ndarray:
    (xc, yc), (MA, ma), ang = el
    a, b, t = MA / 2.0, ma / 2.0, np.deg2rad(ang)
    R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    Q = R @ np.diag([1 / a ** 2, 1 / b ** 2]) @ R.T
    c = np.array([xc, yc])
    return np.block([[Q, -(Q @ c)[:, None]], [-(Q @ c)[None, :], np.array([[c @ Q @ c - 1.0]])]])


def conic_dist(E: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Distancia aproximada (de Sampson) de puntos a la cónica."""
    X = np.c_[pts, np.ones(len(pts))]
    EX = X @ E.T
    num = np.einsum("ij,ij->i", X, EX) ** 2
    den = EX[:, 0] ** 2 + EX[:, 1] ** 2 + 1e-12
    return np.sqrt(num / (4 * den))


def ellipse_coverage(el, pts: np.ndarray, bins=24) -> float:
    """Fracción de sectores angulares (24) del contorno de la elipse que tienen píxeles de apoyo."""
    (xc, yc), (MA, ma), ang = el
    t = np.deg2rad(ang)
    R = np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])
    q = (pts - [xc, yc]) @ R.T
    th = np.arctan2(q[:, 1] / max(ma / 2, 1e-3), q[:, 0] / max(MA / 2, 1e-3))
    h = np.histogram(th, bins=bins, range=(-np.pi, np.pi))[0]
    return float((h > 0).mean())


def ransac_ellipse(pts: np.ndarray, rng, iters=3000, tol=1.8, min_inliers=110, min_cov=0.4):
    """Elipse con más apoyo repartido por el contorno. Devuelve (elipse cv2, matriz, inliers) o None."""
    n = len(pts)
    if n < min_inliers:
        return None
    best, best_score = None, 0.0
    for _ in range(iters):
        idx = rng.choice(n, 8, replace=False)
        try:
            el = cv2.fitEllipse(pts[idx].astype(np.float32))
        except cv2.error:
            continue
        (xc, yc), (MA, ma), _ = el
        lo, hi = min(MA, ma), max(MA, ma)
        if lo < 14 or hi < 120 or hi > 1100 or hi / max(lo, 1e-3) > 16 or not (-100 < xc < W + 100 and -100 < yc < H + 100):
            continue
        E = ellipse_matrix(el)
        inl = np.nonzero(conic_dist(E, pts) < tol)[0]
        if len(inl) < min_inliers:
            continue
        cov = ellipse_coverage(el, pts[inl])
        score = len(inl) * (0.3 + 0.7 * cov)
        if cov >= min_cov and score > best_score:
            best, best_score = (el, E, inl), score
    if best is None:
        return None
    el = cv2.fitEllipse(pts[best[2]].astype(np.float32))
    E = ellipse_matrix(el)
    inl = np.nonzero(conic_dist(E, pts) < tol)[0]
    return el, E, inl


def line_conic_intersections(p0, d, E):
    """Puntos (en la imagen) donde la recta p0 + t·d corta la cónica E."""
    P = np.array([p0[0], p0[1], 1.0]); D = np.array([d[0], d[1], 0.0])
    a, b, c = D @ E @ D, 2 * P @ E @ D, P @ E @ P
    disc = b * b - 4 * a * c
    if disc <= 0 or abs(a) < 1e-12:
        return None
    t = np.array([(-b - np.sqrt(disc)) / (2 * a), (-b + np.sqrt(disc)) / (2 * a)])
    return np.array([p0 + ti * d for ti in t])


# ------------------------------------------------------------------ resolución de la homografía
def _lorentz(phi, b1, b2):
    """Giro φ y 'boost' (b1, b2) en O(2,1): preserva diag(1,1,-1)."""
    c, s = np.cos(phi), np.sin(phi)
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    r = np.hypot(b1, b2)
    if r < 1e-12:
        return Rz
    ux, uy = b1 / r, b2 / r
    ch, sh = np.cosh(r), np.sinh(r)
    B = np.array([[1 + (ch - 1) * ux * ux, (ch - 1) * ux * uy, sh * ux],
                  [(ch - 1) * ux * uy, 1 + (ch - 1) * uy * uy, sh * uy],
                  [sh * ux, sh * uy, ch]])
    return B @ Rz


def solve_homography(E: np.ndarray, pt1: np.ndarray, pt2: np.ndarray):
    """H campo->imagen (campo con origen en el córner: X = x' + 52.5, Y = y' + 34) o None.

    pt1, pt2: puntos de la elipse donde la línea central la corta (imágenes de (0, ±R) en cualquiera de los dos órdenes).
    """
    w, V = np.linalg.eigh(E)
    # Dos autovalores del mismo signo y uno opuesto
    sgn = np.sign(w)
    odd = np.argmax(np.abs(sgn.sum() - sgn) == 2) if abs(sgn.sum()) == 1 else None
    if abs(sgn.sum()) != 1:
        return None
    k = int(np.nonzero(sgn != np.sign(sgn.sum()))[0][0])
    order = [i for i in range(3) if i != k] + [k]
    Vs, ws = V[:, order], np.abs(w[order])
    if np.sign(w[k]) > 0:
        pass  # E tiene dos negativos: se trabaja con -E, que es la misma cónica
    A = Vs @ np.diag(1.0 / np.sqrt(ws))
    Ainv = np.linalg.inv(A)
    a1 = Ainv @ np.r_[pt1, 1.0]; a1 /= a1[2]
    a2 = Ainv @ np.r_[pt2, 1.0]; a2 /= a2[2]
    # normalizar a la cónica unidad (puntos sobre x²+y²=z²)
    def unit(a):
        r = np.hypot(a[0], a[1])
        return np.array([a[0] / r, a[1] / r, 1.0]) if r > 1e-9 else a

    a1, a2 = unit(a1), unit(a2)
    S = np.diag([1 / R_CIRCLE, 1 / R_CIRCLE, 1.0])
    Tshift = np.array([[1, 0, -HALF_L], [0, 1, -HALF_W], [0, 0, 1.0]])   # córner -> centro

    def Hof(x):
        M = _lorentz(*x[:3])
        return A @ M @ S @ Tshift

    def residual(x):
        M = _lorentz(*x[:3]); f = np.exp(x[3])
        res = []
        # (0, -R) y (0, +R) en coordenadas unidad (0, -1, 1), (0, 1, 1) deben ir a a1, a2
        for q, a in (((0.0, -1.0, 1.0), a1), ((0.0, 1.0, 1.0), a2)):
            m = M @ np.array(q); m = m / m[2]
            res += [m[0] - a[0], m[1] - a[1]]
        Hm = Hof(x)
        Kinv = np.array([[1 / f, 0, -CX / f], [0, 1 / f, -CY / f], [0, 0, 1.0]])
        g = Kinv @ Hm
        h1, h2 = g[:, 0], g[:, 1]
        res += [h1 @ h2 / (np.linalg.norm(h1) * np.linalg.norm(h2) + 1e-12),
                (np.linalg.norm(h1) - np.linalg.norm(h2)) / (np.linalg.norm(h1) + np.linalg.norm(h2) + 1e-12)]
        return res

    def residual_p(x):          # con prior débil sobre la focal: desempata las soluciones mal condicionadas
        return residual(x) + [F_PRIOR[2] * (x[3] - np.log(F_PRIOR[0])) / F_PRIOR[1]]

    best = None
    rng = np.random.default_rng(0)
    for _ in range(60):
        x0 = np.r_[rng.uniform(-np.pi, np.pi), rng.normal(0, 0.8, 2), np.log(rng.uniform(250, 3500))]
        try:
            sol = least_squares(residual_p, x0, method="lm", xtol=1e-12, ftol=1e-12, max_nfev=400)
        except Exception:
            continue
        if best is None or sol.cost < best.cost:
            best = sol
    if best is None or 0.5 * float(np.sum(np.square(residual(best.x)))) > MAX_COST:
        return None
    Hm = Hof(best.x)
    return Hm / Hm[2, 2], float(np.exp(best.x[3])), best.cost


# ------------------------------------------------------------------ cámara física y validación
def camera_from_H(H_fi: np.ndarray, f: float):
    """(R, t, C): con K cuadrada de punto principal centrado, H campo(X,Y,1)->imagen. Altura de la cámara = C[2]."""
    K = np.array([[f, 0, CX], [0, f, CY], [0, 0, 1.0]])
    g = np.linalg.inv(K) @ H_fi
    lam = 1.0 / np.linalg.norm(g[:, 0])
    r1, r2, t = g[:, 0] * lam, g[:, 1] * lam, g[:, 2] * lam
    if t[2] < 0:                       # el origen del campo debe quedar delante de la cámara
        r1, r2, t = -r1, -r2, -t
    r3 = np.cross(r1, r2)
    Rm = np.c_[r1, r2, r3]
    return Rm, t, -Rm.T @ t


def detect_candidates(img: np.ndarray, boxes=None, seed=0, n_lines=5):
    """Lista de candidatos (recta, elipse) y el conjunto de píxeles. Cada recta se prueba contra la elipse del resto."""
    from .ptz import long_line_pixels, thin_lines
    from .refine import line_mask
    rng = np.random.default_rng(seed)
    lines, _ = line_mask(img, boxes, relaxed=True)
    lines = thin_lines(lines)
    px = long_line_pixels(lines, min_diag=40, max_pts=6000, rng=rng)
    if len(px) < 200:
        return [], px, "pocas líneas"
    # rectas candidatas: se quitan los inliers de cada una para encontrar la siguiente
    remaining = np.arange(len(px)); cands = []
    for _ in range(n_lines):
        sub = px[remaining]
        p0, d, inl = ransac_line(sub, rng, iters=1200)
        if p0 is None:
            break
        length = float(np.ptp(sub[inl] @ d))
        if length >= 100:
            cands.append(dict(p0=p0, d=d, length=length, inliers=remaining[inl]))
        remaining = np.delete(remaining, inl)
        if len(remaining) < 100:
            break
    if not cands:
        return [], px, "sin línea"
    out = []
    for c in cands:
        dist_line = np.abs((px[:, 0] - c["p0"][0]) * c["d"][1] - (px[:, 1] - c["p0"][1]) * c["d"][0])
        rest = px[dist_line > 5]
        e = ransac_ellipse(rest, rng)
        if e is None:
            continue
        el, E, ie = e
        ints = line_conic_intersections(c["p0"], c["d"], E)
        if ints is None:
            continue
        # la recta debe ser una cuerda "diametral": el segmento entre las dos intersecciones es ancho
        # comparado con el eje menor (el arco plano falso es una tangente casi: cuerda corta)
        chord = float(np.linalg.norm(ints[0] - ints[1]))
        if chord < 0.45 * min(el[1]):
            continue
        out.append(dict(p0=c["p0"], d=c["d"], line_len=c["length"], el=el, E=E, ellipse_inliers=len(ie), ints=ints, chord=chord))
    return out, px, None if out else "ninguna recta cruza una elipse"


def detect_center(img, boxes=None, seed=0):
    """Compatibilidad: el primer candidato, o un dict con 'why'."""
    cands, px, why = detect_candidates(img, boxes, seed)
    if not cands:
        return dict(why=why, n=len(px), px=px)
    d = cands[0]; d["n"] = len(px); d["px"] = px
    return d


def calibrate_center(img: np.ndarray, boxes=None, seed=0):
    """H imagen->campo (en nuestras coordenadas, 960x540) a partir del círculo y la línea central, o (None, info).

    Prueba cada candidato (recta, elipse) y las dos asignaciones de extremos; se queda con la solución física
    (cámara por encima del césped, focal razonable) cuyo círculo y línea encajan mejor con las líneas detectadas."""
    from .register import CIRCLE, CLINE, _vis
    from .ptz import thin_lines
    from .refine import line_mask
    from scipy.ndimage import distance_transform_edt
    cands, px, why = detect_candidates(img, boxes, seed)
    if not cands:
        return None, dict(why=why, n=len(px))
    lines, _ = line_mask(img, boxes, relaxed=True)
    dist = distance_transform_edt(1 - thin_lines(lines))
    best = None
    for cand in cands:
        for order in (0, 1):
            pts = cand["ints"] if order == 0 else cand["ints"][::-1]
            out = solve_homography(cand["E"], pts[0], pts[1])
            if out is None:
                continue
            Hfi0, f, cost = out
            # El campo es simétrico respecto a su línea central: probar también la reflexión Y -> 68 - Y,
            # que cambia la quiralidad (y el signo de la altura de la cámara). Solo una pone la cámara sobre el césped.
            for refl in (False, True):
                Hfi = Hfi0 @ np.array([[1, 0, 0], [0, -1, 2 * HALF_W], [0, 0, 1.0]]) if refl else Hfi0
                try:
                    Rm, t, C = camera_from_H(Hfi, f)
                except np.linalg.LinAlgError:
                    continue
                if not (0.3 < C[2] < 40 and 150 < f < 4500):
                    continue
                fr = {}
                for name, P in (("circle", CIRCLE), ("line", CLINE)):
                    q, ok = _vis(Hfi, P, margin=-2)
                    if ok.sum() < 10:
                        fr[name] = 0.0
                        continue
                    qi = np.clip(np.round(q[ok]).astype(int), [0, 0], [W - 1, H - 1])
                    fr[name] = float((dist[qi[:, 1], qi[:, 0]] < 3.0).mean())
                # El círculo proyectado debe verse en buena parte (no una astilla) y la elipse debe tener mucho apoyo
                q, ok = _vis(Hfi, CIRCLE, margin=0)
                visible = float(ok.mean())
                support = min(1.0, cand["ellipse_inliers"] / 200.0)
                if visible < 0.45:
                    continue
                sc = min(fr["circle"], fr["line"]) * support
                if best is None or sc > best["score"]:
                    best = dict(score=sc, circle=fr["circle"], line=fr["line"], Hfi=Hfi, f=f, C=C, cand=cand, cost=cost)
    if best is None:
        return None, dict(why="sin solución física", cands=len(cands))
    Hif = np.linalg.inv(best["Hfi"])
    info = dict(why=None, score=best["score"], circle=best["circle"], line=best["line"], f=best["f"], C=best["C"],
                el=best["cand"]["el"], ints=best["cand"]["ints"], ellipse_inliers=best["cand"]["ellipse_inliers"])
    return Hif / Hif[2, 2], info
