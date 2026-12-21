"""Refinado de la calibración por «render-and-compare» (código propio, OpenCV Apache-2.0 + SciPy BSD).

Idea: se muestrean puntos densos sobre las líneas del campo (plantilla del perfil), se proyectan al fotograma con la
homografía actual y se mide su distancia a la línea blanca más cercana del vídeo (transformada de distancia de la
máscara de líneas). Un optimizador robusto (least_squares, pérdida Huber) ajusta la homografía para que la plantilla
caiga encima de las líneas. Solo se acepta si mejora la cobertura (puntos a < 3 px de una línea) y no deforma el campo.

Uso típico:  H2, info = refinar(img_bgr, H_pix2campo, pitch)
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy.optimize import least_squares


def plantilla(pitch, paso_m: float = 0.5) -> np.ndarray:
    """Puntos (x, y) en metros, origen en la esquina, sobre todas las líneas del campo."""
    L, A = pitch.length, pitch.width
    segs = [((0, 0), (L, 0)), ((0, A), (L, A)), ((0, 0), (0, A)), ((L, 0), (L, A)), ((L / 2, 0), (L / 2, A))]
    for x0, s in ((0, 1), (L, -1)):
        for d, w in ((pitch.box_depth, pitch.box_width), (pitch.goal_area_depth, pitch.goal_area_width)):
            y0, y1, x1 = A / 2 - w / 2, A / 2 + w / 2, x0 + s * d
            segs += [((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1))]
    pts = []
    for (a, b) in segs:
        n = max(2, int(np.hypot(b[0] - a[0], b[1] - a[1]) / paso_m))
        t = np.linspace(0, 1, n)[:, None]; pts.append(np.array(a) * (1 - t) + np.array(b) * t)
    r = pitch.centre_radius; n = int(2 * np.pi * r / paso_m); t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    pts.append(np.c_[L / 2 + r * np.cos(t), A / 2 + r * np.sin(t)])
    # arcos del área (parte fuera del área)
    for xp, s in ((pitch.penalty_spot, 1), (L - pitch.penalty_spot, -1)):
        t = np.linspace(0, 2 * np.pi, n, endpoint=False); arc = np.c_[xp + r * np.cos(t), A / 2 + r * np.sin(t)]
        fuera = (arc[:, 0] - (pitch.box_depth if s > 0 else L - pitch.box_depth)) * s > 0
        pts.append(arc[fuera])
    return np.vstack(pts)


def mascara_lineas(img: np.ndarray) -> np.ndarray:
    """Líneas blancas finas dentro del césped. Fuera: gradas, vallas publicitarias y jugadores (manchas gruesas)."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    verde = cv2.inRange(hsv, (30, 40, 30), (95, 255, 255))
    # zona de juego = la mayor mancha verde, rellena (incluye líneas y jugadores) y algo erosionada
    verde = cv2.morphologyEx(verde, cv2.MORPH_CLOSE, np.ones((31, 31), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(verde)
    if n <= 1:
        return np.zeros(verde.shape, np.uint8)
    zona = (lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))).astype(np.uint8) * 255
    cnts, _ = cv2.findContours(zona, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    zona = np.zeros_like(zona); cv2.drawContours(zona, cnts, -1, 255, -1)
    zona = cv2.erode(zona, np.ones((7, 7), np.uint8))
    v = hsv[..., 2]
    th = cv2.morphologyEx(v, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    blanco = ((th > 25) & (hsv[..., 1] < 90)).astype(np.uint8) * 255
    blanco &= zona
    # jugadores: lo que sobrevive a una apertura gruesa no es una línea (las líneas son finas)
    grueso = cv2.morphologyEx(blanco, cv2.MORPH_OPEN, np.ones((6, 6), np.uint8))
    blanco[cv2.dilate(grueso, np.ones((9, 9), np.uint8)) > 0] = 0
    # y manchas pequeñas y compactas (camisetas, números): fuera los componentes con poca extensión
    n, lab, st, _ = cv2.connectedComponentsWithStats(blanco)
    largo = np.maximum(st[:, cv2.CC_STAT_WIDTH], st[:, cv2.CC_STAT_HEIGHT])
    quitar = np.where(largo < 25)[0]; quitar = quitar[quitar > 0]
    blanco[np.isin(lab, quitar)] = 0
    return blanco


def _proyectar(Hc2p_inv: np.ndarray, P: np.ndarray) -> np.ndarray:
    q = np.c_[P, np.ones(len(P))] @ Hc2p_inv.T
    with np.errstate(divide="ignore", invalid="ignore"):
        return q[:, :2] / q[:, 2:3]


def refinar(img: np.ndarray, H_pix2campo: np.ndarray, pitch, max_px: float = 25.0, umbral_px: float = 3.0):
    """Devuelve (H refinada píxel→campo, info). Si no mejora, devuelve la original."""
    h, w = img.shape[:2]
    mask = mascara_lineas(img)
    if mask.sum() < 255 * 300:
        return H_pix2campo, dict(ok=False, motivo="pocas líneas")
    dist = cv2.distanceTransform(255 - mask, cv2.DIST_L2, 3).astype(np.float32)
    P = plantilla(pitch)
    G = np.linalg.inv(H_pix2campo); G /= G[2, 2]          # campo → píxel

    def visibles(Gm):
        uv = _proyectar(Gm, P)
        ok = np.isfinite(uv).all(1) & (uv[:, 0] >= 2) & (uv[:, 0] < w - 2) & (uv[:, 1] >= 2) & (uv[:, 1] < h - 2)
        return uv, ok

    uv0, ok0 = visibles(G)
    if ok0.sum() < 40:
        return H_pix2campo, dict(ok=False, motivo="plantilla fuera de imagen")
    d0 = cv2.remap(dist, uv0[ok0, 0].astype(np.float32), uv0[ok0, 1].astype(np.float32), cv2.INTER_LINEAR)
    cob0 = float(np.mean(d0 < umbral_px)); P_ok = P[ok0]

    def res(p):
        Gm = G @ np.array([[1 + p[0], p[1], p[2]], [p[3], 1 + p[4], p[5]], [p[6], p[7], 1.0]])
        uv = _proyectar(Gm, P_ok)
        uv = np.nan_to_num(uv, nan=-1e3)
        d = cv2.remap(dist, uv[:, 0].astype(np.float32), uv[:, 1].astype(np.float32), cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_CONSTANT, borderValue=float(max_px))
        return np.minimum(d.ravel(), max_px)

    # escala de los parámetros: la perturbación se aplica en coordenadas de campo (metros)
    sol = least_squares(res, np.zeros(8), loss="huber", f_scale=3.0, diff_step=1e-3,
                        x_scale=np.array([1e-2, 1e-2, 1.0, 1e-2, 1e-2, 1.0, 1e-4, 1e-4]), max_nfev=200)
    G1 = G @ np.array([[1 + sol.x[0], sol.x[1], sol.x[2]], [sol.x[3], 1 + sol.x[4], sol.x[5]], [sol.x[6], sol.x[7], 1.0]])
    uv1, ok1 = visibles(G1)
    if ok1.sum() < 40:
        return H_pix2campo, dict(ok=False, motivo="deriva fuera de imagen", cob0=cob0)
    d1 = cv2.remap(dist, uv1[ok1, 0].astype(np.float32), uv1[ok1, 1].astype(np.float32), cv2.INTER_LINEAR)
    cob1 = float(np.mean(d1 < umbral_px))
    H1 = np.linalg.inv(G1); H1 /= H1[2, 2]
    if cob1 <= cob0 + 0.02:
        return H_pix2campo, dict(ok=False, motivo="no mejora", cob0=cob0, cob1=cob1)
    return H1, dict(ok=True, cob0=round(cob0, 3), cob1=round(cob1, 3))


# ---------------------------------------------------------------------------------------------------------------
# Versión con cámara física (7 parámetros: rotación, posición, focal; centro óptico fijo, píxel cuadrado).
# Una homografía libre tiene 8 grados de libertad y, con pocas líneas a la vista, encaja la plantilla en líneas
# equivocadas; la cámara real no puede deformar el campo de esas maneras.

def _K(f, w, h):
    return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])


def camara_desde_homografia(G: np.ndarray, w: int, h: int):
    """G: campo(m, esquina) → píxel. Devuelve (rvec, t, f) de una cámara pinhole con centro óptico en el centro."""
    cx, cy = w / 2, h / 2
    M = np.linalg.inv(np.array([[1, 0, cx], [0, 1, cy], [0, 0, 1.0]])) @ G
    h1, h2 = M[:, 0], M[:, 1]
    # r1·r2 = 0 → (h1x h2x + h1y h2y)/f² + h1z h2z = 0 ; |r1| = |r2| como respaldo
    num = -(h1[0] * h2[0] + h1[1] * h2[1]); den = h1[2] * h2[2]
    f2 = num / den if abs(den) > 1e-12 else np.nan
    if not np.isfinite(f2) or f2 <= 0:
        den2 = h1[2] ** 2 - h2[2] ** 2
        f2 = -((h1[0] ** 2 + h1[1] ** 2) - (h2[0] ** 2 + h2[1] ** 2)) / den2 if abs(den2) > 1e-12 else (w ** 2)
    f = float(np.sqrt(abs(f2))) if f2 > 0 else float(w)
    B = np.linalg.inv(_K(f, w, h)) @ G
    lam = 1.0 / np.linalg.norm(B[:, 0]); r1, r2, t = B[:, 0] * lam, B[:, 1] * lam, B[:, 2] * lam
    if t[2] < 0: r1, r2, t = -r1, -r2, -t
    Rm = np.c_[r1, r2, np.cross(r1, r2)]; U, _, Vt = np.linalg.svd(Rm); Rm = U @ Vt
    if np.linalg.det(Rm) < 0: Rm[:, 2] *= -1
    return cv2.Rodrigues(Rm)[0].ravel(), t, f


def _G_camara(p, w, h):
    Rm = cv2.Rodrigues(p[:3])[0]
    return _K(np.exp(p[6]), w, h) @ np.c_[Rm[:, 0], Rm[:, 1], p[3:6]]


def plausible(pos, f, pitch, w, alto_min: float = 2.0) -> bool:
    """Cámara físicamente razonable: por encima del suelo (≥ 2 m), fuera del rectángulo de juego, focal sensata."""
    x, y, z = pos; alto = -z                       # el eje z de la cámara apunta hacia abajo en este sistema
    dentro = (0 < x < pitch.length) and (0 < y < pitch.width)
    return alto >= alto_min and not dentro and 0.25 * w <= f <= 8 * w and abs(x - pitch.length / 2) < 150 and -150 < y < pitch.width + 150


def refinar_camara(img: np.ndarray, H_pix2campo: np.ndarray, pitch, max_px: float = 25.0, umbral_px: float = 3.0,
                   mask: np.ndarray | None = None, cob_min: float = 0.75, inicio: np.ndarray | None = None,
                   alto_min: float = 2.0, exigir_mejora: bool = True):
    """inicio: parámetros de cámara de un fotograma vecino aceptado (seguimiento); se prueba además de la de Pizarra."""
    h, w = img.shape[:2]
    mask = mascara_lineas(img) if mask is None else mask
    if mask.sum() < 255 * 300:
        return H_pix2campo, dict(ok=False, motivo="pocas líneas")
    dist = cv2.distanceTransform(255 - mask, cv2.DIST_L2, 3).astype(np.float32)
    P = plantilla(pitch)
    G0 = np.linalg.inv(H_pix2campo); G0 /= G0[2, 2]
    rv, t, f = camara_desde_homografia(G0, w, h)
    p0 = np.r_[rv, t, np.log(f)]
    candidatos = [p0] + ([np.asarray(inicio, float)] if inicio is not None else [])

    def muestra(Gm, Ps):
        uv = _proyectar(Gm, Ps); ok = np.isfinite(uv).all(1) & (uv[:, 0] >= 2) & (uv[:, 0] < w - 2) & (uv[:, 1] >= 2) & (uv[:, 1] < h - 2)
        return uv, ok

    uv, ok = muestra(G0, P)
    if ok.sum() < 40:
        return H_pix2campo, dict(ok=False, motivo="plantilla fuera de imagen")
    Pv = P[ok]
    def cob(Gm):
        uv, ok = muestra(Gm, P)
        if ok.sum() < 40: return 0.0
        d = cv2.remap(dist, uv[ok, 0].astype(np.float32), uv[ok, 1].astype(np.float32), cv2.INTER_LINEAR)
        return float(np.mean(d < umbral_px))
    cob0 = cob(G0); cob_ini = cob(_G_camara(p0, w, h))

    def res(p):
        uv = np.nan_to_num(_proyectar(_G_camara(p, w, h), Pv), nan=-1e3)
        d = cv2.remap(dist, uv[:, 0].astype(np.float32), uv[:, 1].astype(np.float32), cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_CONSTANT, borderValue=float(max_px))
        return np.minimum(d.ravel(), max_px)

    dist_fino = dist; mejor = None
    for pi in candidatos:
        # fase 1: mapa de distancias suavizado y tope alto (cuenca ancha); fase 2: fino
        dist = cv2.GaussianBlur(np.minimum(dist_fino, 80.0), (0, 0), 6); max_px = 80.0
        sol = least_squares(res, pi, loss="huber", f_scale=15.0, diff_step=1e-4,
                            x_scale=np.array([0.01, 0.01, 0.01, 1, 1, 1, 0.02]), max_nfev=200)
        dist = dist_fino; max_px = 25.0
        sol = least_squares(res, sol.x, loss="huber", f_scale=3.0, diff_step=1e-4,
                            x_scale=np.array([0.01, 0.01, 0.01, 1, 1, 1, 0.02]), max_nfev=200)
        G1 = _G_camara(sol.x, w, h); c1 = cob(G1)
        Rm = cv2.Rodrigues(sol.x[:3])[0]; pos = -Rm.T @ sol.x[3:6]; f1 = float(np.exp(sol.x[6]))
        ok = plausible(pos, f1, pitch, w, alto_min)
        if ok and (mejor is None or c1 > mejor[1]):
            mejor = (sol.x, c1, pos, f1)
    if mejor is None:
        return H_pix2campo, dict(ok=False, motivo="cámara imposible", cob0=round(cob0, 3))
    x1, cob1, pos, f1 = mejor
    G1 = _G_camara(x1, w, h); H1 = np.linalg.inv(G1); H1 /= H1[2, 2]
    info = dict(cob0=round(cob0, 3), cob1=round(cob1, 3), f=round(f1, 1), pos=np.round(pos, 1).tolist(), params=x1.tolist())
    if cob1 < cob_min or (exigir_mejora and cob1 <= cob0 + 0.02):
        return H_pix2campo, dict(ok=False, motivo="no mejora o poca cobertura", **info)
    return H1, dict(ok=True, **info)


def _params_mirando(pos, objetivo, f):
    """Cámara (rvec, t, log f) en pos (x, y, z; z hacia abajo) mirando a objetivo, sin alabeo."""
    d = np.asarray(objetivo, float) - pos; d /= np.linalg.norm(d)
    x = np.cross(d, [0.0, 0.0, 1.0]); x /= np.linalg.norm(x)
    y = np.cross(d, x)
    if y[2] < 0: x, y = -x, -y                     # el eje y de la imagen apunta hacia abajo (z del mundo)
    Rm = np.vstack([x, y, d])
    if np.linalg.det(Rm) < 0: x = -x; Rm = np.vstack([x, y, d])
    return np.r_[cv2.Rodrigues(Rm)[0].ravel(), -Rm @ pos, np.log(f)]


def _G_lote(C, w, h):
    """Homografías campo→píxel para un lote de parámetros (n, 7)."""
    R = np.stack([cv2.Rodrigues(c[:3])[0] for c in C]); f = np.exp(C[:, 6])
    K = np.zeros((len(C), 3, 3)); K[:, 0, 0] = f; K[:, 1, 1] = f; K[:, 0, 2] = w / 2; K[:, 1, 2] = h / 2; K[:, 2, 2] = 1
    return K @ np.stack([R[:, :, 0], R[:, :, 1], C[:, 3:6]], axis=2)


def _puntuar_lote(C, w, h, dist, P1, Pd, M, umbral_px):
    """Puntuación en los dos sentidos para un lote: (fracción de plantilla sobre líneas) × (fracción de líneas explicadas)."""
    from scipy.spatial import cKDTree
    G = _G_lote(C, w, h)
    q = np.einsum('nij,kj->nki', G, np.c_[P1, np.ones(len(P1))])
    z = q[..., 2]; uv = q[..., :2] / np.where(z > 1e-6, z, np.nan)[..., None]
    dentro = (z > 1e-6) & (uv[..., 0] >= 2) & (uv[..., 0] < w - 2) & (uv[..., 1] >= 2) & (uv[..., 1] < h - 2)
    n = dentro.sum(1)
    u = np.clip(np.nan_to_num(uv[..., 0]), 0, w - 1).astype(np.int32); v = np.clip(np.nan_to_num(uv[..., 1]), 0, h - 1).astype(np.int32)
    cerca = (dist[v, u] < umbral_px) & dentro
    cubre = np.where(n >= 60, cerca.sum(1) / np.maximum(n, 1), 0.0)
    punt = np.zeros(len(C))
    for i in np.nonzero(cubre >= 0.3)[0]:                       # el sentido contrario solo para los prometedores
        qd = np.c_[Pd, np.ones(len(Pd))] @ G[i].T; ok = qd[:, 2] > 1e-6; uvd = qd[ok, :2] / qd[ok, 2:3]
        uvd = uvd[(np.abs(uvd[:, 0] - w / 2) < w) & (np.abs(uvd[:, 1] - h / 2) < h)]
        if len(uvd) < 20: continue
        punt[i] = cubre[i] * float(np.mean(cKDTree(uvd).query(M, distance_upper_bound=2 * umbral_px)[0] < 2 * umbral_px))
    return punt


def buscar_camara_global(img: np.ndarray, pitch, mask: np.ndarray, top: int = 20, umbral_px: float = 4.0, semilla: int = 0):
    """Para cámaras fijas cuando la calibración de partida está lejos. Dos niveles: (1) rejilla gruesa de cámaras en la
    banda (altura, posición, distancia, punto de mira, focal); (2) muestreo local alrededor de las mejores. Puntúa en los
    dos sentidos (plantilla→líneas y líneas→plantilla). Devuelve [(parámetros, puntuación)] para refinar."""
    h, w = img.shape[:2]; L, W = pitch.length, pitch.width; rng = np.random.default_rng(semilla)
    dist = cv2.distanceTransform(255 - mask, cv2.DIST_L2, 3).astype(np.float32)
    P1 = plantilla(pitch, paso_m=1.0); Pd = plantilla(pitch, paso_m=0.25)
    ys, xs = np.nonzero(mask); sel = rng.choice(len(xs), min(400, len(xs)), replace=False)
    M = np.c_[xs[sel], ys[sel]].astype(float)
    def mirando(c):   # c = (x, y, alto, tx, ty, f)
        return _params_mirando(np.array([c[0], c[1], -c[2]]), (c[3], c[4], 0.0), c[5])
    gr = []
    for lado in (-1, 1):
        for alto in (1.8, 2.8, 4, 6, 9, 13):
            for atras in (0.5, 2, 4, 8):
                yc = -atras if lado < 0 else W + atras
                for xc in np.linspace(0.05 * L, 0.95 * L, 11):
                    for tx in np.linspace(0.05 * L, 0.95 * L, 11):
                        for ty in (0.15 * W, 0.35 * W, 0.5 * W, 0.65 * W, 0.85 * W):
                            for fr in (0.5, 0.7, 0.9, 1.15, 1.5, 2.0):
                                gr.append((xc, yc, alto, tx, ty, fr * w))
    gr = np.array(gr); C = np.array([mirando(c) for c in gr])
    punt = np.concatenate([_puntuar_lote(C[k:k + 4000], w, h, dist, P1, Pd, M, umbral_px) for k in range(0, len(C), 4000)])
    # nivel 2: 150 muestras alrededor de cada una de las 40 mejores (pasos ~ la mitad de la rejilla)
    paso = np.array([0.04 * L, 1.5, 0.6, 0.04 * L, 0.08 * W, 0.12 * w])
    finos = []
    for i in np.argsort(-punt)[:40]:
        c = gr[i] + rng.normal(0, 1, (150, 6)) * paso
        c[:, 2] = np.clip(c[:, 2], 1.3, 30); c[:, 5] = np.clip(c[:, 5], 0.3 * w, 4 * w)
        lado = -1 if gr[i, 1] < 0 else 1
        c[:, 1] = np.where(lado < 0, np.minimum(c[:, 1], -0.2), np.maximum(c[:, 1], W + 0.2))
        finos.append(c)
    gf = np.vstack(finos); Cf = np.array([mirando(c) for c in gf])
    pf = np.concatenate([_puntuar_lote(Cf[k:k + 4000], w, h, dist, P1, Pd, M, umbral_px) for k in range(0, len(Cf), 4000)])
    Ct = np.vstack([C, Cf]); pt = np.r_[punt, pf]
    return [(Ct[i], float(pt[i])) for i in np.argsort(-pt)[:top]]


def _explica(H, mask, pitch, umbral_px=8.0):
    """Fracción de píxeles de la máscara a < umbral de la plantilla proyectada con H (píxel→campo)."""
    from scipy.spatial import cKDTree
    h, w = mask.shape; G = np.linalg.inv(H)
    uv = _proyectar(G, plantilla(pitch, paso_m=0.25)); uv = uv[np.isfinite(uv).all(1)]
    uv = uv[(np.abs(uv[:, 0] - w / 2) < w) & (np.abs(uv[:, 1] - h / 2) < h)]
    ys, xs = np.nonzero(mask)
    if len(uv) < 20 or len(xs) == 0: return 0.0
    sel = np.random.default_rng(0).choice(len(xs), min(1000, len(xs)), replace=False)
    return float(np.mean(cKDTree(uv).query(np.c_[xs[sel], ys[sel]], distance_upper_bound=umbral_px)[0] < umbral_px))


def calibrar_global(img: np.ndarray, pitch, mask: np.ndarray, cob_min: float = 0.6, top: int = 20):
    """Búsqueda global + refinado físico de los mejores candidatos. Devuelve (H píxel→campo, info)."""
    h, w = img.shape[:2]; mejor = None
    for p, s in buscar_camara_global(img, pitch, mask, top=top):
        G = _G_camara(p, w, h); H0 = np.linalg.inv(G); H0 /= H0[2, 2]
        H1, info = refinar_camara(img, H0, pitch, mask=mask, cob_min=cob_min, alto_min=1.2, exigir_mejora=False)
        if not info.get("ok"): continue
        c = _explica(H1, mask, pitch) * info["cob1"]
        if mejor is None or c > mejor[1]["puntuacion"]:
            info["puntuacion"] = round(c, 3); mejor = (H1, info, s)
    if mejor is None:
        return None, dict(ok=False, motivo="sin candidato plausible")
    H1, info, s = mejor
    return H1, dict(info, puntuacion_rejilla=round(s, 3))
