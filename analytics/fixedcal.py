"""Calibración de cámara FIJA (móvil en trípode) a partir de puntos del campo marcados a mano.

Modelo físico completo, una sola vez para todo el partido:
  - intrínsecos: focal f (píxel cuadrado), punto principal en el centro de la imagen,
    distorsión radial k1, k2 (los gran angulares de móvil curvan las líneas rectas);
  - extrínsecos: rotación R y traslación t de la cámara respecto al campo (césped en Z=0).

Acepta puntos con las dos coordenadas conocidas (córner, esquina del área...) y "puntos sobre
línea" con una sola coordenada (la otra NaN): por ejemplo, un clic en la banda del fondo (Y=68).

imagen -> campo: se quita la distorsión del píxel y se corta el rayo con el plano del césped.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import cv2
import numpy as np
from scipy.optimize import least_squares


@dataclass
class FixedCamera:
    w: int
    h: int
    f: float
    k1: float
    k2: float
    rvec: list
    tvec: list
    rms_px: float = float("nan")

    # ------------------------------------------------------------------ básicos
    @property
    def K(self) -> np.ndarray:
        return np.array([[self.f, 0, self.w / 2.0], [0, self.f, self.h / 2.0], [0, 0, 1.0]])

    @property
    def dist(self) -> np.ndarray:
        return np.array([self.k1, self.k2, 0.0, 0.0])

    @property
    def H_undist(self) -> np.ndarray:
        """Homografía campo -> imagen SIN distorsión (píxeles ideales)."""
        R, _ = cv2.Rodrigues(np.asarray(self.rvec, float))
        Hm = self.K @ np.c_[R[:, 0], R[:, 1], np.asarray(self.tvec, float)]
        return Hm / Hm[2, 2]

    @property
    def position(self) -> np.ndarray:
        R, _ = cv2.Rodrigues(np.asarray(self.rvec, float))
        return (-R.T @ np.asarray(self.tvec, float)).ravel()

    def to_dict(self) -> dict:
        d = asdict(self)
        d["rvec"] = [float(x) for x in np.ravel(self.rvec)]
        d["tvec"] = [float(x) for x in np.ravel(self.tvec)]
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "FixedCamera":
        return cls(**d)

    # ------------------------------------------------------------------ proyecciones
    def field_to_image(self, XY: np.ndarray, Z: np.ndarray | float = 0.0) -> np.ndarray:
        XY = np.atleast_2d(np.asarray(XY, float))
        P = np.c_[XY, np.broadcast_to(np.asarray(Z, float), (len(XY),))]
        q, _ = cv2.projectPoints(P, np.asarray(self.rvec, float), np.asarray(self.tvec, float), self.K, self.dist)
        return q.reshape(-1, 2)

    def image_to_field(self, uv: np.ndarray) -> np.ndarray:
        uv = np.atleast_2d(np.asarray(uv, float)).reshape(-1, 1, 2)
        und = cv2.undistortPoints(uv, self.K, self.dist, P=self.K).reshape(-1, 2)
        q = np.c_[und, np.ones(len(und))] @ np.linalg.inv(self.H_undist).T
        return q[:, :2] / q[:, 2:3]

    def in_view(self, XY: np.ndarray, margin: float = 0.0) -> np.ndarray:
        """Delante de la cámara, dentro de la imagen y en la zona donde la distorsión es monótona: fuera de ella el
        polinomio de distorsión 'pliega' puntos de detrás del encuadre hacia dentro de la imagen."""
        XY = np.atleast_2d(np.asarray(XY, float))
        R, _ = cv2.Rodrigues(np.asarray(self.rvec, float))
        P = np.c_[XY, np.zeros(len(XY))] @ R.T + np.ravel(self.tvec)
        z = P[:, 2]
        r2 = (P[:, 0] ** 2 + P[:, 1] ** 2) / np.maximum(z, 1e-6) ** 2
        k1, k2 = self.k1, self.k2
        mono = 1 + 3 * k1 * r2 + 5 * k2 * r2 ** 2 > 0.2          # d(r·(1+k1 r²+k2 r⁴))/dr > 0
        r2max = ((self.w / 2) ** 2 + (self.h / 2) ** 2) / self.f ** 2 * 2.5
        ok = (z > 0.1) & mono & (r2 < r2max)
        q = np.full((len(XY), 2), np.nan)
        if ok.any():
            q[ok] = self.field_to_image(XY[ok])
        return ok & (q[:, 0] >= -margin) & (q[:, 0] < self.w + margin) & (q[:, 1] >= -margin) & (q[:, 1] < self.h + margin)

    def in_front(self, XY: np.ndarray) -> np.ndarray:
        R, _ = cv2.Rodrigues(np.asarray(self.rvec, float))
        P = np.c_[np.atleast_2d(XY), np.zeros(len(np.atleast_2d(XY)))]
        return (P @ R.T + np.ravel(self.tvec))[:, 2] > 0.1


# ---------------------------------------------------------------------- ajuste
def _init_from_homography(pts: np.ndarray, w: int, h: int):
    """Inicialización sin distorsión: homografía con los puntos completos y descomposición en f, R, t."""
    full = pts[~np.isnan(pts[:, 2:4]).any(axis=1)]
    if len(full) < 4:
        raise ValueError("hacen falta al menos 4 puntos con las dos coordenadas conocidas")
    Hm, _ = cv2.findHomography(full[:, 2:4], full[:, 0:2], 0)
    c = np.array([[1, 0, -w / 2.0], [0, 1, -h / 2.0], [0, 0, 1.0]])
    M = c @ Hm
    # r1 ⟂ r2 con K = diag(f, f, 1): f² = -(m11 m12 + m21 m22) / (m31 m32)
    f2 = -(M[0, 0] * M[0, 1] + M[1, 0] * M[1, 1]) / (M[2, 0] * M[2, 1] + 1e-15)
    cands = [np.sqrt(f2)] if np.isfinite(f2) and f2 > 0 else []
    # alternativa robusta: igualdad de normas |r1| = |r2|
    a = (M[0, 0] ** 2 + M[1, 0] ** 2) - (M[0, 1] ** 2 + M[1, 1] ** 2)
    b = M[2, 1] ** 2 - M[2, 0] ** 2
    if abs(b) > 1e-15 and a / b > 0:
        cands.append(np.sqrt(a / b))
    cands += [0.6 * w, 0.9 * w, 1.4 * w]
    out = []
    for f in cands:
        Kinv = np.diag([1 / f, 1 / f, 1.0])
        B = Kinv @ M
        lam = 2.0 / (np.linalg.norm(B[:, 0]) + np.linalg.norm(B[:, 1]))
        for s in (lam, -lam):
            r1, r2, t = s * B[:, 0], s * B[:, 1], s * B[:, 2]
            R = np.c_[r1, r2, np.cross(r1, r2)]
            U, _, Vt = np.linalg.svd(R)
            R = U @ Vt
            if np.linalg.det(R) < 0:
                continue
            if t[2] <= 0:          # el campo debe quedar delante de la cámara
                continue
            rvec, _ = cv2.Rodrigues(R)
            out.append((float(f), rvec.ravel(), t.ravel()))
    return out


def _unpack(x, use_dist):
    """x = [log f, (k1, k2,) rvec(3), tvec(3)]."""
    if use_dist:
        return np.exp(x[0]), x[1], x[2], x[3:6], x[6:9]
    return np.exp(x[0]), 0.0, 0.0, x[1:4], x[4:7]


def _residuals(x, pts, w, h, use_dist, prior=True):
    f, k1, k2, rvec, tvec = _unpack(x, use_dist)
    K = np.array([[f, 0, w / 2.0], [0, f, h / 2.0], [0, 0, 1.0]])
    dist = np.array([k1, k2, 0, 0])
    res = []
    full = ~np.isnan(pts[:, 2:4]).any(axis=1)
    if full.any():
        P = np.c_[pts[full, 2:4], np.zeros(full.sum())]
        q, _ = cv2.projectPoints(P, rvec, tvec, K, dist)
        res.append((q.reshape(-1, 2) - pts[full, 0:2]).ravel())
    # puntos sobre línea: se quita la distorsión del clic y se mide su distancia (px ideales) a la recta
    # proyectada por la homografía sin distorsión. Analítico y rápido.
    lp = pts[~full]
    if len(lp):
        R, _ = cv2.Rodrigues(np.asarray(rvec, float))
        Hm = K @ np.c_[R[:, 0], R[:, 1], np.asarray(tvec, float)]
        Hinv_T = np.linalg.inv(Hm).T
        und = cv2.undistortPoints(lp[:, 0:2].reshape(-1, 1, 2), K, dist, P=K).reshape(-1, 2)
        # recta del campo: X = c -> (1, 0, -c); Y = c -> (0, 1, -c)
        Lf = np.where(np.isnan(lp[:, 2:3]), np.c_[np.zeros(len(lp)), np.ones(len(lp)), -lp[:, 3]],
                      np.c_[np.ones(len(lp)), np.zeros(len(lp)), -np.nan_to_num(lp[:, 2])])
        Li = Lf @ Hinv_T.T
        d = np.abs(np.sum(Li * np.c_[und, np.ones(len(und))], axis=1)) / np.hypot(Li[:, 0], Li[:, 1])
        res.append(d)
    if use_dist and prior:       # prior suave: distorsión pequeña salvo que los datos digan otra cosa
        res.append([k1 / 0.3 * 2.0, k2 / 0.3 * 2.0])
    return np.concatenate([np.ravel(r) for r in res])


def fit(points, w: int, h: int, distortion: bool | str = "auto") -> FixedCamera:
    """points: iterable de (u, v, X, Y) con X o Y = NaN para puntos sobre línea.
    distortion: True / False / "auto" (la modela si hay al menos 8 puntos).

    No se impone el signo de la altura: depende de la orientación de los ejes del campo frente a la imagen
    (con el eje Y hacia la cámara, la cámara real queda en Z<0). La solución espejo no encaja con la imagen."""
    pts = np.asarray(points, float)
    use_dist = (len(pts) >= 8) if distortion == "auto" else bool(distortion)
    n_obs = 2 * int((~np.isnan(pts[:, 2:4]).any(axis=1)).sum()) + int(np.isnan(pts[:, 2:4]).any(axis=1).sum())
    best = None
    for f0, r0, t0 in _init_from_homography(pts, w, h):
        x = np.r_[np.log(f0), r0, t0]
        stages = [False, True] if use_dist else [False]
        for ud in stages:
            if ud:
                x = np.r_[x[0], 0.0, 0.0, x[1:]]
            try:
                sol = least_squares(_residuals, x, args=(pts, w, h, ud), method="trf", max_nfev=4000)
            except Exception:
                break
            x = sol.x
        else:
            f, k1, k2, rv, tv = _unpack(x, use_dist)
            cam = FixedCamera(w, h, float(f), float(k1), float(k2), list(map(float, rv)), list(map(float, tv)))
            r = _residuals(x, pts, w, h, use_dist, prior=False)
            cam.rms_px = float(np.sqrt(np.sum(r ** 2) / max(n_obs, 1)))
            full = pts[~np.isnan(pts[:, 2:4]).any(axis=1), 2:4]
            if not cam.in_front(full).all() or not (0.15 * w < f < 6 * w):
                continue
            cost = float(np.sum(r ** 2))
            if best is None or cost < best[0]:
                best = (cost, cam)
    if best is None:
        raise ValueError("no se encontró una cámara física compatible con los puntos")
    return best[1]


# ---------------------------------------------------------------------- afinado automático con las líneas blancas
# Segmentos del campo (FIFA 105x68): (eje, valor, desde, hasta). eje "x": línea X=valor con Y en [desde, hasta].
def segments_for(pitch=None) -> list:
    """Líneas pintadas del campo (eje, valor, desde, hasta) en metros, según el perfil del partido."""
    from .profile import DEFAULT
    p = pitch or DEFAULT
    L, W, bd, bh = p.length, p.width, p.box_depth, p.box_half_w
    gd, gh = p.goal_area_depth, p.goal_area_width / 2
    seg = [("y", 0.0, 0, L), ("y", W, 0, L), ("x", 0.0, 0, W), ("x", L, 0, W), ("x", L / 2, 0, W)]
    if bd > 0:
        seg += [("x", bd, W / 2 - bh, W / 2 + bh), ("x", L - bd, W / 2 - bh, W / 2 + bh),
                ("y", W / 2 - bh, 0, bd), ("y", W / 2 + bh, 0, bd), ("y", W / 2 - bh, L - bd, L), ("y", W / 2 + bh, L - bd, L)]
    if gd > 0 and gh > 0:
        seg += [("x", gd, W / 2 - gh, W / 2 + gh), ("x", L - gd, W / 2 - gh, W / 2 + gh),
                ("y", W / 2 - gh, 0, gd), ("y", W / 2 + gh, 0, gd), ("y", W / 2 - gh, L - gd, L), ("y", W / 2 + gh, L - gd, L)]
    return seg


SEGMENTS = segments_for()                              # fútbol 11 de 105 x 68 (lo de siempre)
CENTRE = (52.5, 34.0, 9.15)


def use_pitch(pitch) -> None:
    """La calibración manual ajusta contra las líneas del campo de ESTE partido."""
    global SEGMENTS, CENTRE
    SEGMENTS = segments_for(pitch)
    if pitch is not None:
        CENTRE = (pitch.length / 2, pitch.width / 2, pitch.centre_radius)
        from .refine import set_line_color
        set_line_color(getattr(pitch, "line_color", "white"))


def _segment_samples(step=0.25):
    out = []
    for k, (ax, val, a, b) in enumerate(SEGMENTS):
        t = np.arange(a, b + 1e-9, step)
        P = np.c_[np.full(len(t), val), t] if ax == "x" else np.c_[t, np.full(len(t), val)]
        out.append((k, P))
    return out


def background(video_path: str, n: int = 60, max_frames: int | None = None) -> np.ndarray:
    """Mediana de n fotogramas repartidos: con cámara fija borra a los jugadores y deja las líneas limpias."""
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if max_frames:
        total = min(total, max_frames)
    frames = []
    for t in np.linspace(0, total - 1, n).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t)); ok, f = cap.read()
        if ok:
            frames.append(f)
    return np.median(np.stack(frames), axis=0).astype(np.uint8)


def line_pixels(img: np.ndarray, max_pts: int = 4000, seed: int = 0, subpixel: bool = True) -> np.ndarray:
    """Centros de los trazos blancos finos sobre el césped. Se parte del esqueleto de la máscara de líneas y,
    con subpixel=True, cada punto se lleva al centro de brillo del trazo en la dirección perpendicular
    (centroide del 'top-hat' en una ventana de 7x7): el esqueleto morfológico se desvía ~1 px del centro real."""
    from .refine import line_contrast, line_mask
    lines, _ = line_mask(img, None, relaxed=True)
    try:
        skel = cv2.ximgproc.thinning(lines * 255)
    except AttributeError:          # sin opencv-contrib
        skel = _thin(lines)
    ys, xs = np.nonzero(skel)
    pts = np.c_[xs, ys].astype(float)
    if len(pts) > max_pts:
        pts = pts[np.random.default_rng(seed).choice(len(pts), max_pts, replace=False)]
    if not subpixel or not len(pts):
        return pts
    th = line_contrast(img).astype(np.float32)
    th = np.where(lines > 0, th, 0).astype(np.float32)
    # dirección local del trazo por el tensor de estructura del top-hat suavizado
    gx = cv2.Sobel(cv2.GaussianBlur(th, (0, 0), 1.5), cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(cv2.GaussianBlur(th, (0, 0), 1.5), cv2.CV_32F, 0, 1)
    Jxx = cv2.GaussianBlur(gx * gx, (0, 0), 3); Jyy = cv2.GaussianBlur(gy * gy, (0, 0), 3); Jxy = cv2.GaussianBlur(gx * gy, (0, 0), 3)
    h, w = th.shape
    out = []
    for x, y in pts.astype(int):
        a, b, c = Jxx[y, x], Jyy[y, x], Jxy[y, x]
        ang = 0.5 * np.arctan2(2 * c, a - b)          # dirección del gradiente dominante = normal al trazo
        n = np.array([np.cos(ang), np.sin(ang)])
        ts = np.arange(-4, 4.01, 0.5)
        sx = np.clip(x + ts * n[0], 0, w - 1.001); sy = np.clip(y + ts * n[1], 0, h - 1.001)
        x0, y0 = sx.astype(int), sy.astype(int); fx, fy = sx - x0, sy - y0
        val = (th[y0, x0] * (1 - fx) * (1 - fy) + th[y0, x0 + 1] * fx * (1 - fy)
               + th[y0 + 1, x0] * (1 - fx) * fy + th[y0 + 1, x0 + 1] * fx * fy)
        if val.sum() <= 0:
            out.append((x, y)); continue
        t = float((ts * val).sum() / val.sum())
        out.append((x + t * n[0], y + t * n[1]))
    return np.array(out, float)


def _thin(mask: np.ndarray) -> np.ndarray:
    m = (mask > 0).astype(np.uint8); skel = np.zeros_like(m)
    el = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    while cv2.countNonZero(m):                            # con 0 y 1, restar es «m y no la dilatada»
        er = cv2.erode(m, el)
        cv2.bitwise_or(skel, cv2.subtract(m, cv2.dilate(er, el)), skel)
        m = er
    return skel


def refine(cam: FixedCamera, clicks, px: np.ndarray, radii=(30, 20, 14, 10, 7, 5, 4, 3, 3), min_seg_pts=15,
           click_rep=(4, 4, 2, 1, 0, 0, 0, 0, 0)) -> tuple[FixedCamera, dict]:
    """Afina la cámara con los píxeles de línea px (N,2): cada píxel se asigna al segmento del campo proyectado
    más cercano (si está a menos de r px), se reajusta con los clics + esos puntos sobre línea, y se repite
    reduciendo r. Los segmentos con pocos píxeles se ignoran (evita enganchar ruido)."""
    clicks = np.asarray(clicks, float)
    samples = _segment_samples()
    info = {}
    for it, r in enumerate(radii):
        rep = click_rep[min(it, len(click_rep) - 1)]
        best_d = np.full(len(px), np.inf); best_k = np.full(len(px), -1)
        for k, P in samples:
            ok = cam.in_view(P, margin=50)
            if ok.sum() < 2:
                continue
            q = cam.field_to_image(P[ok])
            if len(q) < 2:
                continue
            # distancia de cada píxel a la polilínea muestreada (densa: 0,25 m)
            from scipy.spatial import cKDTree
            d, _ = cKDTree(q).query(px, distance_upper_bound=r)
            better = d < best_d
            best_d[better] = d[better]; best_k[better] = k
        rows = []
        used = {}
        for k in np.unique(best_k[best_k >= 0]):
            sel = px[best_k == k]
            if len(sel) < min_seg_pts:
                continue
            ax, val, _, _ = SEGMENTS[k]
            used[k] = len(sel)
            for u, v in sel[:: max(1, len(sel) // 150)]:          # como mucho 150 por segmento
                rows.append([u, v, val, np.nan] if ax == "x" else [u, v, np.nan, val])
        if not rows:
            break
        allp = np.vstack([clicks, np.array(rows)])
        # al principio los clics pesan más (la asignación aún es dudosa); al final mandan las líneas,
        # que son cientos de puntos con 1-2 px de error frente a 3-5 px de un clic
        allp = np.vstack([allp] + [clicks] * rep)
        try:
            cam = _fit_from(cam, allp)
        except ValueError:
            break
        info = dict(radius=r, segments={f"{SEGMENTS[k][0]}={SEGMENTS[k][1]}": n for k, n in used.items()},
                    n_line=len(rows), rms_px=cam.rms_px)
    return cam, info


def _fit_from(cam: FixedCamera, pts: np.ndarray) -> FixedCamera:
    """Ajuste local partiendo de una cámara ya razonable (sin reinicializar por homografía)."""
    x0 = np.r_[np.log(cam.f), cam.k1, cam.k2, np.ravel(cam.rvec), np.ravel(cam.tvec)]
    sol = least_squares(_residuals, x0, args=(pts, cam.w, cam.h, True), method="trf", loss="soft_l1",
                        f_scale=3.0, max_nfev=3000)
    f, k1, k2, rv, tv = _unpack(sol.x, True)
    out = FixedCamera(cam.w, cam.h, float(f), float(k1), float(k2), list(map(float, rv)), list(map(float, tv)))
    r = _residuals(sol.x, pts, cam.w, cam.h, True, prior=False)
    out.rms_px = float(np.sqrt(np.median(r ** 2)))
    return out


MAX_CLICK_DRIFT_PX = 6.0


def explained(cam: FixedCamera, px: np.ndarray, tol: float = 2.0) -> float:
    """Fracción de píxeles de línea a menos de tol px de alguna línea del modelo (incluido el círculo central).
    Puntuación sin verdad de referencia: sirve para elegir entre calibraciones candidatas en vídeo real."""
    from scipy.spatial import cKDTree
    qs = []
    a = np.linspace(0, 2 * np.pi, 720)
    extra = [np.c_[CENTRE[0] + CENTRE[2] * np.cos(a), CENTRE[1] + CENTRE[2] * np.sin(a)]]
    for _, P in _segment_samples(0.05) + [(None, e) for e in extra]:
        ok = cam.in_view(P, margin=5)
        if ok.sum() >= 2:
            qs.append(cam.field_to_image(P[ok]))
    if not qs:
        return 0.0
    d, _ = cKDTree(np.vstack(qs)).query(px, distance_upper_bound=tol)
    return float(np.isfinite(d).mean())


def calibrate(clicks, px: np.ndarray, w: int, h: int, n_starts: int = 10, click_sigma: float = 3.0, seed: int = 0):
    """Calibración completa de cámara fija: varios arranques (clics perturbados con su error típico) + afinado con
    las líneas; gana la que explica más píxeles de línea. Devuelve (cámara, info)."""
    rng = np.random.default_rng(seed)
    clicks = np.asarray(clicks, float)
    best = None
    for s in range(n_starts):
        c = clicks.copy()
        if s:
            c[:, 0:2] += rng.normal(0, click_sigma, (len(c), 2))
        try:
            cam0 = fit(c, w, h, distortion=False)
            cam1, info = refine(cam0, clicks, px)
        except ValueError:
            continue
        sc = explained(cam1, px)
        if best is None or sc > best[0]:
            best = (sc, cam1, dict(info, explained=sc, start=s))
    if best is None:
        raise ValueError("no se pudo calibrar")
    cam, info = best[1], best[2]
    # Salvaguarda (comprobada en vídeo real): carteles, gradas o sombras pueden arrastrar el afinado fuera de las
    # líneas verdaderas. El usuario sabe dónde puso cada clic: si el resultado se aleja más de MAX_CLICK_DRIFT_PX de
    # ellos, se descarta el afinado y se queda la calibración solo con clics.
    def click_rms(c):
        full = clicks[~np.isnan(clicks[:, 2:4]).any(axis=1)]
        return float(np.sqrt(np.mean(np.sum((c.field_to_image(full[:, 2:4]) - full[:, 0:2]) ** 2, axis=1))))
    try:
        base = fit(clicks, w, h, distortion=True)
    except ValueError:
        base = None
    info["click_rms_px"] = click_rms(cam)
    if base is not None and (info["click_rms_px"] > MAX_CLICK_DRIFT_PX):
        info["refined_rejected"] = True
        return base, dict(info, explained=explained(base, px), start=-1)
    return cam, info
