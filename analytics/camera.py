"""Calibración del campo para vídeo con cámara que gira y hace zoom (operador amateur).

Idea: el operador mueve la cámara desde un punto fijo (giro + zoom). Entre dos fotogramas
consecutivos todo el fondo estático (gradas, muros, árboles, líneas) se mueve según una
homografía de imagen M_t, que se mide con mucha precisión siguiendo puntos del fondo
(flujo óptico), tapando a los jugadores, que sí se mueven.

1. Anclas: fotogramas donde el modelo de líneas da una homografía imagen->campo fiable
   (RANSAC estricto, puntos repartidos, coherente con las anclas vecinas).
2. Propagación: la calibración de cada ancla se arrastra a los demás fotogramas con el
   movimiento acumulado de la cámara, hacia delante y hacia atrás (análisis offline), y se
   mezclan las dos anclas más cercanas según su distancia en el tiempo.

Así un fotograma sin líneas visibles (o con líneas mal reconocidas) hereda la calibración de
los buenos. No se usa estimación de profundidad: el campo es plano y la homografía es exacta.
"""
from __future__ import annotations

import cv2
import numpy as np
import supervision as sv
from tqdm import tqdm

from .pipeline import VERTICES_M, PITCH_LENGTH, PITCH_WIDTH

FLOW_W = 960                 # ancho al que se calcula el flujo óptico
MIN_FLOW_INLIERS = 40        # por debajo = corte de plano (se rompe la cadena)
ANCHOR_RANSAC_M = 1.0
ANCHOR_MIN_INLIERS = 5
ANCHOR_MIN_AREA_M2 = 120.0
AGREE_M = 2.5                # dos anclas "coinciden" si difieren menos de esto (media en el césped)
AGREE_WINDOW_S = 4.0
MAX_PROPAGATE_S = 30.0


# ---------------------------------------------------------------- pasada sobre el vídeo
def camera_pass(video: str, pitch_model, boxes_by_frame: dict[int, np.ndarray], device: str,
                kp_stride: int = 2, max_frames: int | None = None, half: bool = True):
    """Devuelve (kp_xy[n,32,2], kp_conf[n,32] (NaN si no se evaluó), M[n,3,3], ok[n])."""
    info = sv.VideoInfo.from_video_path(video)
    n = info.total_frames if max_frames is None else min(info.total_frames, max_frames)
    s = FLOW_W / info.width
    S, Si = np.diag([s, s, 1.0]), np.diag([1 / s, 1 / s, 1.0])
    kp_xy = np.full((n, 32, 2), np.nan, np.float32)
    kp_conf = np.full((n, 32), np.nan, np.float32)
    M = np.tile(np.eye(3), (n, 1, 1))
    ok = np.zeros(n, bool)
    prev_gray = None
    for f, frame in enumerate(tqdm(sv.get_video_frames_generator(video), total=n, desc="cámara")):
        if f >= n:
            break
        small = cv2.resize(frame, (FLOW_W, int(info.height * s)))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        if prev_gray is not None:
            mask = np.full(gray.shape, 255, np.uint8)
            for b in boxes_by_frame.get(f - 1, []):
                x1, y1, x2, y2 = (np.array(b) * s).astype(int)
                cv2.rectangle(mask, (x1 - 6, y1 - 6), (x2 + 6, y2 + 6), 0, -1)
            p0 = cv2.goodFeaturesToTrack(prev_gray, maxCorners=500, qualityLevel=0.01, minDistance=8, mask=mask)
            if p0 is not None and len(p0) >= MIN_FLOW_INLIERS:
                p1, st, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, p0, None, winSize=(21, 21), maxLevel=3)
                good = st.ravel() == 1
                if good.sum() >= MIN_FLOW_INLIERS:
                    Hs, inl = cv2.findHomography(p0[good], p1[good], cv2.RANSAC, 2.0)
                    if Hs is not None and inl.sum() >= MIN_FLOW_INLIERS:
                        M[f] = Si @ Hs @ S   # píxeles (resolución completa) f-1 -> f
                        ok[f] = True
        prev_gray = gray
        if pitch_model is not None and f % kp_stride == 0:
            r = pitch_model(frame, half=half, verbose=False)[0]
            kp = sv.KeyPoints.from_ultralytics(r)
            if len(kp.xy):
                kp_xy[f] = kp.xy[0]
                kp_conf[f] = kp.confidence[0] if kp.confidence is not None else 1.0
    return kp_xy, kp_conf, M, ok


def movimiento_guardado(npz, n: int):
    """(M[n,3,3], ok[n]) con el movimiento que ya midió el análisis (camera_flow.npz), sin volver a recorrer el vídeo. Se midió cada
    `stride` fotogramas: los intermedios se reparten por igual y, multiplicados, dan justo lo medido. None si no llega al final."""
    try:
        with np.load(npz) as z:
            fs, Mz, okz = z["frames"].astype(int), z["M"].astype(float), z["ok"].astype(bool)
    except (OSError, KeyError, ValueError):
        return None
    if len(fs) < 2 or fs[0] > 5 or fs[-1] < 0.98 * n - 5:
        return None
    M, ok = np.tile(np.eye(3), (n, 1, 1)), np.zeros(n, bool)
    for a, b, m, o in zip(fs[:-1], fs[1:], Mz[1:], okz[1:]):
        if b >= n:
            break
        if not o or b <= a:
            ok[a + 1:b] = True                            # el corte, solo en el fotograma en que se vio
            continue
        m = m / m[2, 2]
        antes = np.eye(3)
        for j in range(1, b - a + 1):
            T = np.eye(3) + (m - np.eye(3)) * j / (b - a)
            M[a + j] = T @ np.linalg.inv(antes); ok[a + j] = True
            antes = T
    ok[fs[fs < n][-1] + 1:] = True                        # los últimos sin medir: quietos
    return M, ok


# ---------------------------------------------------------------- resolución offline
def _grid(w, h):
    """Puntos de imagen donde comparar calibraciones: la mitad inferior (donde está el césped)."""
    xs, ys = np.linspace(0.1 * w, 0.9 * w, 5), np.linspace(0.45 * h, 0.95 * h, 4)
    return np.array([[x, y] for y in ys for x in xs], np.float32)


def _proj(H, pts):
    return cv2.perspectiveTransform(pts.reshape(-1, 1, 2), H).reshape(-1, 2)


def _anchor(xy, conf, w, h, kp_conf_min=0.5):
    mask = (conf > kp_conf_min) & (xy[:, 0] > 1) & (xy[:, 1] > 1) & (xy[:, 0] < w - 1) & (xy[:, 1] < h - 1)
    if mask.sum() < ANCHOR_MIN_INLIERS:
        return None
    src, dst = xy[mask].astype(np.float32), VERTICES_M[mask]
    H, inl = cv2.findHomography(src, dst, cv2.RANSAC, ANCHOR_RANSAC_M)
    if H is None or inl is None or inl.sum() < ANCHOR_MIN_INLIERS:
        return None
    inl = inl.ravel().astype(bool)
    if cv2.contourArea(cv2.convexHull(dst[inl].reshape(-1, 1, 2))) < ANCHOR_MIN_AREA_M2:
        return None
    if cv2.contourArea(cv2.convexHull(src[inl].reshape(-1, 1, 2))) < 0.02 * w * h:
        return None
    H = H / H[2, 2]
    p = _proj(H, np.array([[w / 2, h * 0.7], [w * 0.1, h * 0.95], [w * 0.9, h * 0.95]], np.float32))
    if not np.all((p[:, 0] > -25) & (p[:, 0] < PITCH_LENGTH + 25) & (p[:, 1] > -25) & (p[:, 1] < PITCH_WIDTH + 25)):
        return None
    return H


def manual_anchor(points: list[dict], landmarks: dict[str, tuple[float, float]]) -> np.ndarray | None:
    """Homografía a partir de puntos marcados a mano: [{"id": landmark, "x": px, "y": py}, ...]."""
    pairs = [(p["x"], p["y"], *landmarks[p["id"]]) for p in points if p.get("id") in landmarks]
    if len(pairs) < 4:
        return None
    a = np.array(pairs, np.float32)
    H, _ = cv2.findHomography(a[:, :2], a[:, 2:], 0)  # mínimos cuadrados: el usuario no inventa puntos
    return None if H is None else H / H[2, 2]


WEIGHT_FLOOR = 0.3
DRIFT_TAU_S = 60.0   # escala temporal del peso: los puntos a 1 min pesan e^-1 respecto a los del propio frame


def _weighted_homography(src: np.ndarray, dst: np.ndarray, w: np.ndarray) -> np.ndarray | None:
    """DLT por mínimos cuadrados ponderados (con normalización de Hartley).

    dst puede tener NaN en X o en Y: es un punto sobre una línea conocida (p. ej. la banda,
    Y = 68, sin saber a qué X). Aporta solo la ecuación de la coordenada conocida.
    """
    def norm(p):
        p = p[~np.isnan(p).any(axis=1)] if np.isnan(p).any() else p
        m = p.mean(axis=0)
        d = np.mean(np.linalg.norm(p - m, axis=1)) or 1.0
        k = np.sqrt(2) / d
        return np.array([[k, 0, -k * m[0]], [0, k, -k * m[1]], [0, 0, 1]])
    full = ~np.isnan(dst).any(axis=1)
    if full.sum() >= 2:
        Td = norm(dst[full])
    else:  # solo líneas: normalizar con el campo entero
        Td = np.array([[2 / 105, 0, -1], [0, 2 / 68, -1], [0, 0, 1]])
    Ts = norm(src)
    s = (np.c_[src, np.ones(len(src))] @ Ts.T)[:, :2]
    Xn = np.where(np.isnan(dst[:, 0]), np.nan, Td[0, 0] * dst[:, 0] + Td[0, 2])
    Yn = np.where(np.isnan(dst[:, 1]), np.nan, Td[1, 1] * dst[:, 1] + Td[1, 2])
    rows = []
    for (x, y), X, Y, wi in zip(s, Xn, Yn, np.sqrt(w)):
        if not np.isnan(X):
            rows.append(wi * np.array([-x, -y, -1, 0, 0, 0, x * X, y * X, X]))
        if not np.isnan(Y):
            rows.append(wi * np.array([0, 0, 0, -x, -y, -1, x * Y, y * Y, Y]))
    if len(rows) < 8:
        return None
    _, _, vt = np.linalg.svd(np.array(rows))
    Hn = vt[-1].reshape(3, 3)
    H = np.linalg.inv(Td) @ Hn @ Ts
    return None if abs(H[2, 2]) < 1e-12 else H / H[2, 2]


def _degenerate(Href: np.ndarray, f: int, C: np.ndarray, w: int, h: int) -> bool:
    """¿Aplasta la calibración la zona visible del campo? (área proyectada diminuta o absurda)."""
    H = Href @ np.linalg.inv(C[f])
    quad = np.float32([[0.1 * w, 0.45 * h], [0.9 * w, 0.45 * h], [0.9 * w, 0.95 * h], [0.1 * w, 0.95 * h]])
    q = cv2.perspectiveTransform(quad.reshape(-1, 1, 2), H).reshape(-1, 2)
    if not np.all(np.isfinite(q)):
        return True
    area = abs(cv2.contourArea(q.astype(np.float32)))
    return area < 40.0 or area > 105 * 68 * 1.5


def _solve_manual(points: dict[int, list[tuple]], C: np.ndarray, seg: np.ndarray, n: int, fps: float, w: int, h: int):
    """Calibración a partir de puntos marcados a mano, corrigiendo la deriva por tramos.

    1. Cada punto (px, py) marcado en el frame f se lleva a la referencia de su plano continuo
       con el movimiento acumulado de la cámara (inv(C[f])).
    2. Para cada fotograma marcado se ajusta una homografía LOCAL con todos los puntos del plano,
       ponderados por cercanía en el tiempo (e^(-|Δt|/τ)): los puntos lejanos aportan geometría
       (p. ej. el área cuando se marcó solo el círculo) pero pesan poco, así la deriva acumulada
       del seguimiento de la cámara no contamina la calibración local.
    3. Cada frame mezcla las calibraciones locales de los dos fotogramas marcados más cercanos,
       según su distancia en el tiempo.
    """
    Hs: dict[int, np.ndarray] = {}
    residuals: dict[int, list[float]] = {}
    by_seg: dict[int, list] = {}
    for f, pts in points.items():
        if 0 <= f < n:
            Ci = np.linalg.inv(C[f])
            for px, py, X, Y in pts:
                r = Ci @ np.array([px, py, 1.0])
                by_seg.setdefault(int(seg[f]), []).append((f, r[0] / r[2], r[1] / r[2], X, Y))
    quad = np.float32([[0.1 * w, 0.45 * h], [0.9 * w, 0.45 * h], [0.1 * w, 0.95 * h], [0.9 * w, 0.95 * h]])
    tau = DRIFT_TAU_S * fps
    used = 0
    for s, rows in by_seg.items():
        a = np.array([r[1:] for r in rows], np.float64)
        frames_of = np.array([r[0] for r in rows])
        n_eq = int((~np.isnan(a[:, 2:])).sum())
        full = a[~np.isnan(a[:, 2:]).any(axis=1)]
        if n_eq < 8 or (len(full) >= 4 and len(full) == len(a)
                        and np.linalg.matrix_rank(np.c_[full[:, 2:], np.ones(len(full))]) < 3):
            continue   # menos de 8 ecuaciones, o solo puntos y todos colineales en el campo
        local: dict[int, np.ndarray] = {}
        for af in sorted(set(frames_of.tolist())):
            # peso temporal con suelo: los puntos lejanos pesan poco pero nunca cero, así la geometría
            # del conjunto evita que un fotograma con pocos clics (p. ej. dos sobre la misma línea) colapse
            wts = np.maximum(np.exp(-np.abs(frames_of - af) / tau), WEIGHT_FLOOR)
            wts[frames_of == af] *= 4.0          # los puntos del propio fotograma mandan
            H = _weighted_homography(a[:, :2], a[:, 2:], wts)
            if H is None or _degenerate(H, af, C, w, h):
                continue
            local[af] = H
            own = frames_of == af
            pred = cv2.perspectiveTransform(a[own, :2].reshape(-1, 1, 2), H).reshape(-1, 2)
            diff = np.nan_to_num(pred - a[own, 2:], nan=0.0)   # en puntos sobre línea solo cuenta la coordenada conocida
            residuals[af] = np.linalg.norm(diff, axis=1).tolist()
        if not local:
            continue
        used += 1
        keys = np.array(sorted(local))
        for t in np.where(seg == s)[0]:
            j = np.searchsorted(keys, t)
            cands = [int(keys[k]) for k in (j - 1, j) if 0 <= k < len(keys)]
            Ct_inv = np.linalg.inv(C[t])
            if len(cands) == 1:
                H = local[cands[0]] @ Ct_inv
            else:
                pts, wts = [], []
                for af in cands:
                    Ha = local[af] @ Ct_inv
                    pts.append(cv2.perspectiveTransform(quad.reshape(-1, 1, 2), Ha).reshape(-1, 2))
                    wts.append(1.0 / (1 + abs(af - t)))
                q = np.average(np.stack(pts), axis=0, weights=wts).astype(np.float32)
                H = cv2.getPerspectiveTransform(quad, q).astype(np.float64)
            Hs[int(t)] = H / H[2, 2]
    diag = dict(method="manual", anchors=len(points), camera_segments=int(seg[-1] + 1) if n else 0,
                segments_calibrated=used, coverage=round(len(Hs) / max(n, 1), 3),
                residual_m={str(f): round(float(np.mean(v)), 2) for f, v in sorted(residuals.items())},
                residual_max_m=round(max((max(v) for v in residuals.values()), default=0.0), 2))
    return Hs, diag


def solve(kp_xy, kp_conf, M, ok, w, h, fps, manual: dict[int, list[tuple]] | None = None):
    """Homografía imagen->campo por frame (dict frame->H). También devuelve diagnóstico.

    Con `manual` (frame -> [(px, py, X, Y), ...] marcados por el usuario) se hace un ajuste
    conjunto por plano continuo de cámara (ver _solve_manual).
    """
    n = len(M)
    grid = _grid(w, h)
    # segmentos de cámara continuos (se rompen cuando no se pudo medir el movimiento)
    seg = np.cumsum(~ok)
    # movimiento acumulado dentro de cada segmento: C[t] lleva píxeles del inicio del segmento a t
    C = np.zeros_like(M)
    for t in range(n):
        C[t] = np.eye(3) if (t == 0 or not ok[t]) else M[t] @ C[t - 1]
        C[t] /= C[t][2, 2]

    def carry(Ha, a, t):
        """Lleva la calibración del frame a al frame t (mismo segmento)."""
        R = C[a] @ np.linalg.inv(C[t])          # píxeles t -> píxeles a
        H = Ha @ R
        return H / H[2, 2]

    if manual:
        return _solve_manual(manual, C, seg, n, fps, w, h)

    anchors = {}
    for t in range(n):
        if np.isnan(kp_conf[t, 0]):
            continue
        H = _anchor(kp_xy[t], kp_conf[t], w, h)
        if H is not None:
            anchors[t] = H
    cand = sorted(anchors)

    # validar cada ancla contra las vecinas del mismo segmento
    win = int(AGREE_WINDOW_S * fps)
    good = []
    for i, a in enumerate(cand):
        pa = _proj(anchors[a], grid)
        agree = 0
        for b in cand[max(0, i - 40): i + 40]:
            if b == a or abs(b - a) > win or seg[b] != seg[a]:
                continue
            if np.mean(np.linalg.norm(_proj(carry(anchors[b], b, a), grid) - pa, axis=1)) < AGREE_M:
                agree += 1
        if agree >= 2:
            good.append(a)

    # propagar: para cada frame, las dos anclas buenas más cercanas del mismo segmento
    Hs: dict[int, np.ndarray] = {}
    maxp = int(MAX_PROPAGATE_S * fps)
    good_arr = np.array(good)
    quad = np.float32([[0.1 * w, 0.45 * h], [0.9 * w, 0.45 * h], [0.1 * w, 0.95 * h], [0.9 * w, 0.95 * h]])
    for t in range(n):
        if not len(good_arr):
            break
        j = np.searchsorted(good_arr, t)
        cands = []
        for k in (j - 1, j):
            if 0 <= k < len(good_arr):
                a = int(good_arr[k])
                if seg[a] == seg[t] and abs(a - t) <= maxp:
                    cands.append(a)
        if not cands:
            continue
        pts, wts = [], []
        for a in cands:
            pts.append(_proj(carry(anchors[a], a, t), quad))
            wts.append(1.0 / (1 + abs(a - t)))
        q = np.average(np.stack(pts), axis=0, weights=wts).astype(np.float32)
        Hs[t] = cv2.getPerspectiveTransform(quad, q)

    diag = dict(anchor_candidates=len(cand), anchors_good=len(good), camera_segments=int(seg[-1] + 1) if n else 0,
                coverage=round(len(Hs) / max(n, 1), 3), flow_ok=round(float(ok.mean()), 3))
    return Hs, diag
