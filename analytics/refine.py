"""Afinado automático de la calibración alineando las líneas del campo con la imagen.

Parte de una homografía aproximada (la calibración manual propagada con el movimiento de la
cámara) y la corrige en cada fotograma clave para que las líneas del campo reglamentario,
proyectadas en la imagen, caigan sobre los píxeles de línea blanca del césped:

1. Píxeles de línea: estructuras finas y claras (top-hat sobre el brillo), poco saturadas, dentro
   del césped y fuera de las cajas de los jugadores.
2. Transformada de distancia: para cada píxel, a cuántos píxeles está la línea blanca más cercana.
3. Se proyectan puntos de las líneas del modelo y se busca una corrección de imagen Δ (homografía
   cercana a la identidad) que minimiza su distancia a las líneas (mínimos cuadrados robustos,
   con regularización para que no se vaya lejos cuando hay pocas líneas a la vista).
4. Solo se acepta si encajan suficientes puntos y la corrección es razonable.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy.optimize import least_squares

L, W, R = 105.0, 68.0, 9.15
TRUNC = 25.0          # px: distancia máxima considerada (más lejos = no es esa línea)
MATCH_PX = 4.0        # px: un punto "encaja" si queda a menos de esto de una línea
MIN_MATCHED = 120     # puntos de modelo que deben encajar tras afinar
MAX_SHIFT = 160.0     # px: corrección máxima permitida en las esquinas de la zona de césped


def model_points(step: float = 0.4) -> np.ndarray:
    """Puntos (en metros) sobre las líneas del campo reglamentario."""
    pts = []
    def seg(a, b):
        n = max(2, int(np.hypot(b[0] - a[0], b[1] - a[1]) / step))
        pts.extend(np.linspace(a, b, n))
    def arc(cx, cy, a0, a1):
        n = max(8, int(R * abs(a1 - a0) / step))
        pts.extend([[cx + R * np.cos(a), cy + R * np.sin(a)] for a in np.linspace(a0, a1, n)])
    for a, b in [((0, 0), (L, 0)), ((L, 0), (L, W)), ((L, W), (0, W)), ((0, W), (0, 0)), ((L / 2, 0), (L / 2, W))]:
        seg(a, b)
    arc(L / 2, W / 2, 0, 2 * np.pi)
    pb, ga = (W - 40.32) / 2, (W - 18.32) / 2
    for x0, s in ((0, 1), (L, -1)):
        for y0, d in ((pb, 16.5), (ga, 5.5)):
            seg((x0, y0), (x0 + s * d, y0)); seg((x0 + s * d, y0), (x0 + s * d, W - y0)); seg((x0 + s * d, W - y0), (x0, W - y0))
        ang = np.arccos(5.5 / R)
        arc(x0 + s * 11, W / 2, -ang, ang) if s > 0 else arc(x0 + s * 11, W / 2, np.pi - ang, np.pi + ang)
    return np.array(pts, np.float64)


MODEL = model_points()


LINE_COLOR = "white"


def set_line_color(color: str | None) -> None:
    """Color de las líneas que se buscan en la imagen (todo el que llama a line_mask lo hereda)."""
    global LINE_COLOR
    LINE_COLOR = color if color in ("white", "blue", "yellow", "red") else "white"


def line_contrast(img: np.ndarray, color: str | None = None) -> np.ndarray:
    """Cuánto destaca cada píxel como trazo fino del color de línea frente al césped que lo rodea.
    Blanco: top-hat del brillo. Color: contraste local del canal Lab que lo separa del verde-amarillo del
    césped (azul: b* más bajo que alrededor; amarillo: b* más alto; rojo: a* más alto)."""
    color = color or LINE_COLOR
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17) if color == "white" else (21, 21))
    if color == "white":
        return cv2.morphologyEx(cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[..., 2], cv2.MORPH_TOPHAT, k)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    if color == "blue":
        return cv2.morphologyEx(lab[..., 2], cv2.MORPH_BLACKHAT, k)
    if color == "yellow":
        return cv2.morphologyEx(lab[..., 2], cv2.MORPH_TOPHAT, k)
    return cv2.morphologyEx(lab[..., 1], cv2.MORPH_TOPHAT, k)


def use_pitch(pitch) -> None:
    """Modelo de líneas del campo de ESTE partido (medidas reales, formato) para el afinado."""
    global L, W, R, MODEL
    set_line_color(getattr(pitch, "line_color", "white"))
    from .fixedcal import segments_for
    L, W, R = pitch.length, pitch.width, pitch.centre_radius
    pts = []
    for ax, val, a, b in segments_for(pitch):
        s = np.arange(a, b + 1e-6, 0.4)
        pts.append(np.c_[np.full_like(s, val), s] if ax == "x" else np.c_[s, np.full_like(s, val)])
    t = np.linspace(0, 2 * np.pi, max(24, int(2 * np.pi * R / 0.4)))
    pts.append(np.c_[L / 2 + R * np.cos(t), W / 2 + R * np.sin(t)])
    MODEL = np.vstack(pts).astype(np.float64)


def pitch_mask(img: np.ndarray) -> np.ndarray:
    """Terreno de juego por el color del PROPIO vídeo (verde, amarillento o marrón de césped seco): color dominante
    de la franja central inferior en Lab y píxeles parecidos a él; se queda la región conectada más grande.
    Unido al rango fijo de verdes de antes (que solo, en césped seco, descartaba casi todo el campo; y sin él, con césped
    verde se perdían sombras y franjas: Las Palmas 0,34 → 0,36, Arsenal–Chelsea 0,52 → 0,59 de encaje)."""
    h, w = img.shape[:2]
    small = cv2.resize(img, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    sh, sw = lab.shape[:2]
    ref = np.median(lab[int(sh * 0.55):int(sh * 0.95), int(sw * 0.2):int(sw * 0.8)].reshape(-1, 3), axis=0)
    # casi sin peso a la luminosidad: sombras y franjas de corte cambian el brillo, no el tono del césped
    d = np.hypot(lab[..., 1] - ref[1], lab[..., 2] - ref[2])
    chroma = float(np.hypot(ref[1] - 128, ref[2] - 128))       # césped seco: casi gris → tolerancia más estrecha
    tol = float(np.clip(4.0 + 0.35 * chroma, 5.0, 12.0))
    dl = np.abs(lab[..., 0] - ref[0])                            # sombras y franjas: brillo distinto, pero no cielo
    m = ((d < tol) & (dl < 70) & (lab[..., 0] > 25)).astype(np.uint8)
    # más el verde "de siempre": con césped verde, las sombras de estadio y las franjas muy marcadas se salen del color
    # de referencia (la unión no pierde nada en césped seco, donde el rango verde no encuentra casi nada)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    m |= (cv2.inRange(hsv, (28, 35, 35), (95, 255, 255)) > 0).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))       # las líneas y los jugadores quedan dentro
    n, lbl, st, _ = cv2.connectedComponentsWithStats(m)
    if n > 1:
        m = (lbl == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    return cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)


def line_mask(img: np.ndarray, boxes: np.ndarray | None, relaxed: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """(máscara de píxeles de línea, máscara de césped). `relaxed`: césped gastado o poco saturado."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    grass = pitch_mask(img)
    grass = cv2.erode(grass, np.ones((9, 9), np.uint8))          # sin el borde del césped (vallas, gradas)
    if LINE_COLOR == "white":
        tophat = cv2.morphologyEx(v, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
        # umbral según el contraste de ESTA imagen: líneas gastadas sobre césped seco apenas destacan 10-15 niveles
        low = np.zeros_like(grass); low[int(grass.shape[0] * 0.35):] = 1   # la grada de arriba no fija el umbral
        th_in = tophat[(grass > 0) & (low > 0)]
        thr = float(np.clip(np.percentile(th_in, 99.3) * 0.55, 10, 22)) if th_in.size > 1000 else 22.0
        # blanco = menos saturado que el césped de alrededor (sobre césped seco la línea toma su tinte: s ≈ 100)
        s_loc = cv2.medianBlur(s, 21).astype(np.int16)
        whiter = (s < 90) | (s.astype(np.int16) < s_loc - 12)
        lines = ((tophat > thr) & whiter & (grass > 0)).astype(np.uint8)
    else:                                   # líneas de color: contraste de color local, sin los trazos blancos
        white = cv2.morphologyEx(v, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
        lines = ((line_contrast(img) > 8) & (white < 30) & (grass > 0)).astype(np.uint8)
    if boxes is not None:
        for x1, y1, x2, y2 in boxes.astype(int):
            cv2.rectangle(lines, (x1 - 8, y1 - 8), (x2 + 8, y2 + 8), 0, -1)
            cv2.rectangle(grass, (x1 - 8, y1 - 8), (x2 + 8, y2 + 8), 0, -1)
    lines = cv2.morphologyEx(lines, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    return lines, grass


def _project(Hpi, P):
    q = np.c_[P, np.ones(len(P))] @ Hpi.T
    return q[:, :2] / q[:, 2:3], q[:, 2]


_CENTER = (960.0, 540.0)


def _delta(params):
    """Corrección de imagen con la física de la cámara: desplazamiento (tx, ty), zoom (log s) y giro
    (θ) alrededor del centro. Cámara fija que gira y hace zoom: no se deforma la perspectiva."""
    tx, ty, ls, th = params
    s, cx, cy = np.exp(ls / 100.0), *_CENTER
    c, si = s * np.cos(th / 100.0), s * np.sin(th / 100.0)
    return np.array([[c, -si, cx - c * cx + si * cy + tx],
                     [si, c, cy - si * cx - c * cy + ty],
                     [0, 0, 1.0]])


def refine_frame(img: np.ndarray, H: np.ndarray, boxes: np.ndarray | None = None, reg: float = 2.0):
    """Afina H (imagen -> campo). Devuelve (H afinada o None, diagnóstico).

    De grueso a fino: primero con un radio de búsqueda amplio (80 px) para acercarse aunque la
    calibración de partida esté lejos, luego 35 y 15 px para ajustar con precisión.
    """
    global _CENTER
    hgt, wid = img.shape[:2]
    _CENTER = (wid / 2.0, hgt / 2.0)
    lines, grass = line_mask(img, boxes)
    if lines.sum() < 300:
        return None, dict(reason="pocas líneas", line_px=int(lines.sum()))
    dt_full = cv2.distanceTransform((1 - lines).astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32)
    field = cv2.dilate(grass, np.ones((61, 61), np.uint8))   # zona donde una línea podría verse
    Hpi = np.linalg.inv(H)
    # signo de "delante de la cámara"
    ref = H @ np.array([wid / 2, hgt * 0.75, 1.0]); ref /= ref[2]
    sgn = np.sign((Hpi @ ref)[2])
    p, wq = _project(Hpi, MODEL)
    inside = (wq * sgn > 0) & (p[:, 0] > 2) & (p[:, 0] < wid - 3) & (p[:, 1] > 2) & (p[:, 1] < hgt - 3)
    p = p[inside]
    if len(p) < 50:
        return None, dict(reason="modelo fuera de imagen")
    vis = field[p[:, 1].astype(int), p[:, 0].astype(int)] > 0        # solo líneas que caen en el campo visible
    p = p[vis]
    if len(p) < 50:
        return None, dict(reason="poco césped visible")
    # submuestrear para que sea rápido y uniforme
    if len(p) > 900:
        p = p[np.linspace(0, len(p) - 1, 900).astype(int)]
    # ICP: emparejar cada punto del modelo con el píxel de línea más cercano dentro de un radio que
    # se va reduciendo, y resolver la corrección (desplazamiento + zoom + giro) en forma cerrada.
    from scipy.ndimage import distance_transform_edt
    dist, (iy, ix) = distance_transform_edt(1 - lines, return_indices=True)

    def sample(q):
        qi = np.clip(np.round(q).astype(int), [0, 0], [wid - 1, hgt - 1])
        return dist[qi[:, 1], qi[:, 0]], np.c_[ix[qi[:, 1], qi[:, 0]], iy[qi[:, 1], qi[:, 0]]].astype(np.float32)

    def apply(D, pts):
        q = np.c_[pts, np.ones(len(pts))] @ D.T
        return q[:, :2] / q[:, 2:3]

    D = np.eye(3)
    before, _ = sample(p)
    before = np.minimum(before, 15.0)
    # fase 1: desplazamiento + zoom + giro (seguro); fase 2: homografía completa con emparejamientos cercanos
    for radius, full in ((60, False), (60, False), (40, False), (30, True), (20, True), (12, True), (8, True), (6, True)):
        q = apply(D, p)
        d, nn = sample(q)
        m = d < radius
        if m.sum() < 30:
            break
        if full:
            G, inl = cv2.findHomography(q[m].astype(np.float32), nn[m], cv2.RANSAC, max(2.5, radius / 4), maxIters=1000)
            if G is None or inl.sum() < 40:
                break
            D = G @ D
        else:
            A, inl = cv2.estimateAffinePartial2D(q[m].astype(np.float32), nn[m], method=cv2.RANSAC,
                                                 ransacReprojThreshold=max(3.0, radius / 3), maxIters=500)
            if A is None:
                break
            D = np.r_[A, [[0, 0, 1]]] @ D
        D /= D[2, 2]
    after, _ = sample(apply(D, p))
    after = np.minimum(after, 15.0)
    corners = np.float32([[0, hgt * 0.4], [wid, hgt * 0.4], [0, hgt], [wid, hgt]])
    moved = np.linalg.norm(cv2.perspectiveTransform(corners.reshape(-1, 1, 2), D).reshape(-1, 2) - corners, axis=1).max()
    matched = int((after < MATCH_PX).sum())
    frac = matched / len(p)
    diag = dict(points=len(p), matched_before=int((before < MATCH_PX).sum()), matched=matched,
                matched_frac=round(frac, 2), mean_before=round(float(before.mean()), 2),
                mean_after=round(float(after.mean()), 2), shift_px=round(float(moved), 1))
    if matched < MIN_MATCHED or frac < 0.4 or after.mean() > 6.0 or moved > 500:
        diag["reason"] = "rechazado"
        Hc = H @ np.linalg.inv(D)
        diag["H_candidate"] = Hc / Hc[2, 2]
        return None, diag
    H2 = H @ np.linalg.inv(D)
    return H2 / H2[2, 2], diag
