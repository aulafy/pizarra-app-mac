"""Calibración estable con el movimiento de cámara medido (cámara de retransmisión que gira y hace zoom).

La homografía imagen→campo de cada fotograma sale de los puntos del campo que ve el modelo: cada una tiene su error, y
de un fotograma al siguiente ese error cambia (el modelo ve otros puntos, o los mismos un poco movidos). Todo el campo
"tiembla" junto, y ese temblor se suma a la velocidad de cada jugador: más distancia, más sprints y velocidades punta
imposibles.

El movimiento de la cámara entre dos fotogramas, en cambio, se mide con mucha precisión siguiendo puntos del fondo
(grada, vallas, líneas) con flujo óptico, sin los jugadores ni los grafismos fijos de la retransmisión. Con él, la
calibración de cualquier fotograma vecino se puede trasladar al actual:  H_j ≈ H_k · A_k · A_j⁻¹ , donde A es el
movimiento acumulado de la cámara. Para cada fotograma se juntan las calibraciones trasladadas de los vecinos (±3σ),
se descartan las que no coinciden y se promedian con peso gaussiano en el tiempo. El resultado sigue el movimiento real
de la cámara fotograma a fotograma, pero su error es el promedio de decenas de calibraciones, no el de una sola.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

FLOW_W = 960
MIN_INLIERS = 40
SIGMA_S = 1.5
OUTLIER_M = 1.5
BLOCK = 1500           # muestras por bloque


def overlay_mask(video: Path, w: int, h: int, samples: int = 40) -> np.ndarray:
    """Grafismos fijos (marcador, logotipo de la cadena): bordes que están en el mismo sitio en casi todos los
    fotogramas. Si se usaran, tirarían del movimiento estimado hacia "cámara quieta"."""
    cap = cv2.VideoCapture(str(video))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    acc, k = None, 0
    for f in np.linspace(0, max(0, n - 1), samples).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
        ok, img = cap.read()
        if not ok:
            continue
        g = cv2.cvtColor(cv2.resize(img, (w, h)), cv2.COLOR_BGR2GRAY)
        e = (cv2.Canny(g, 60, 160) > 0).astype(np.float32)
        e = cv2.dilate(e, np.ones((3, 3), np.uint8))
        acc = e if acc is None else acc + e
        k += 1
    if acc is None:
        return np.zeros((h, w), bool)
    m = (acc / k) > 0.6
    return cv2.dilate(m.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0


def flow_pass(video: Path, dets: pd.DataFrame, stride: int = 2, progress=None) -> dict:
    """Movimiento de cámara entre fotogramas procesados (cada `stride`): M[k] lleva píxeles del fotograma
    frames[k-1] al frames[k] (resolución completa). ok[k] = medida fiable (si no, corte de plano o imagen sin fondo)."""
    cap = cv2.VideoCapture(str(video))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    s = FLOW_W / W
    fh = int(round(H * s))
    S, Si = np.diag([s, s, 1.0]), np.diag([1 / s, 1 / s, 1.0])
    static = overlay_mask(video, FLOW_W, fh)
    boxes = {int(f): g[["x1", "y1", "x2", "y2"]].to_numpy(float) for f, g in dets.groupby("frame")}
    cap = cv2.VideoCapture(str(video))
    frames, Ms, oks, inl = [], [], [], []
    prev, prev_f = None, None
    for f in range(n):
        if progress is not None and f % max(1, n // 50) == 0:
            progress(f / max(1, n))
        if f % stride:
            if not cap.grab():
                break
            continue
        ok, img = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(cv2.resize(img, (FLOW_W, fh)), cv2.COLOR_BGR2GRAY)
        M, good, ni = np.eye(3), False, 0
        if prev is not None:
            mask = np.where(static, 0, 255).astype(np.uint8)
            for b in boxes.get(prev_f, []):
                x1, y1, x2, y2 = (b * s).astype(int)
                cv2.rectangle(mask, (x1 - 6, y1 - 10), (x2 + 6, y2 + 6), 0, -1)
            p0 = cv2.goodFeaturesToTrack(prev, maxCorners=600, qualityLevel=0.01, minDistance=7, mask=mask)
            if p0 is not None and len(p0) >= MIN_INLIERS:
                p1, st, _ = cv2.calcOpticalFlowPyrLK(prev, gray, p0, None, winSize=(21, 21), maxLevel=3)
                pb, st2, _ = cv2.calcOpticalFlowPyrLK(gray, prev, p1, None, winSize=(21, 21), maxLevel=3)
                fb = np.linalg.norm((pb - p0).reshape(-1, 2), axis=1)       # ida y vuelta: descarta puntos dudosos
                sel = (st.ravel() == 1) & (st2.ravel() == 1) & (fb < 0.5)
                if sel.sum() >= MIN_INLIERS:
                    Hs, msk = cv2.findHomography(p0[sel], p1[sel], cv2.RANSAC, 1.0)
                    if Hs is not None and msk.sum() >= MIN_INLIERS:
                        M, good, ni = Si @ Hs @ S, True, int(msk.sum())
        frames.append(f); Ms.append(M); oks.append(good); inl.append(ni)
        prev, prev_f = gray, f
    return dict(frames=np.array(frames), M=np.array(Ms), ok=np.array(oks), inliers=np.array(inl), stride=stride)


def save(flow: dict, path: Path) -> None:
    np.savez_compressed(path, **flow)


def load(path: Path) -> dict | None:
    if not path.exists():
        return None
    z = np.load(path)
    return {k: z[k] for k in z.files}


def stabilize(homs: pd.DataFrame, flow: dict, meta: dict, sigma_s: float = SIGMA_S,
              quality: dict | None = None, reach_s: float | None = None) -> dict[int, np.ndarray]:
    """homs: frame, segment, h0..h8 (imagen→campo). Devuelve {frame: H} para todos los fotogramas de cada tramo,
    como metrics.smooth_homographies.

    quality: {frame: peso} de cada calibración (p. ej. lo bien que encaja con las líneas); las de peso 0 no se usan
    (ni para la mediana con la que se descartan las que no coinciden). reach_s: hasta dónde se buscan vecinos (por
    defecto 3σ); con calibraciones buenas escasas, más lejos (el peso gaussiano sigue prefiriendo las cercanas)."""
    w, h, fps = meta["width"], meta["height"], meta["fps"]
    img_pts = np.float64([[0.1 * w, 0.35 * h], [0.9 * w, 0.35 * h], [0.1 * w, 0.95 * h], [0.9 * w, 0.95 * h]])
    ph = np.c_[img_pts, np.ones(4)]                                  # 4x3
    cols = [f"h{i}" for i in range(9)]
    Hraw = {int(r.frame): np.array([getattr(r, c) for c in cols], float).reshape(3, 3) for r in homs.itertuples()}
    F, M, ok = flow["frames"].astype(int), flow["M"], flow["ok"].astype(bool)
    # tramo de cámara de cada fotograma con movimiento medido: el de la calibración anterior más cercana (las
    # calibraciones pueden ser más espaciadas que el movimiento: cada 2 fotogramas o cada segundo)
    hf = homs["frame"].to_numpy(int); hs = homs["segment"].to_numpy(int)
    order = np.argsort(hf); hf, hs = hf[order], hs[order]
    seg_F = hs[np.clip(np.searchsorted(hf, F, side="right") - 1, 0, len(hf) - 1)] if len(hf) else np.zeros(len(F), int)
    seg_of = dict(zip(F.tolist(), seg_F.tolist()))
    stride = int(flow.get("stride", 2))
    K = int(np.ceil((reach_s if reach_s else 3 * sigma_s) * fps / stride))
    out: dict[int, np.ndarray] = {}
    # cadenas: fotogramas seguidos con movimiento medido y dentro del mismo tramo de cámara
    chains, cur = [], []
    for k, f in enumerate(F):
        if cur and ok[k] and seg_of.get(int(f), -1) == seg_of.get(int(F[cur[-1]]), -2):
            cur.append(k)
        else:
            if cur:
                chains.append(cur)
            cur = [k]
    if cur:
        chains.append(cur)
    src = img_pts.astype(np.float32)
    for ch in chains:
        idx_all = np.array(ch)
        fr_all = F[idx_all]
        n_all = len(idx_all)
        Pm_all = np.full((n_all, 4, 2), np.nan)
        # por bloques (con K muestras de solape a cada lado): memoria acotada en un partido entero sin cortes, y el
        # movimiento acumulado A se reinicia en cada bloque (no arrastra error numérico de horas de vídeo)
        for b0 in range(0, n_all, BLOCK):
            w0, w1 = max(0, b0 - K), min(n_all, b0 + BLOCK + K)
            idx, fr = idx_all[w0:w1], fr_all[w0:w1]
            n = len(idx)
            A = np.empty((n, 3, 3)); A[0] = np.eye(3)
            for i in range(1, n):
                A[i] = M[idx[i]] @ A[i - 1]
                A[i] /= A[i][2, 2]
            Ai = np.linalg.inv(A)
            has = np.array([int(f) in Hraw for f in fr])
            G = np.full((n, 3, 3), np.nan)                           # imagen del 1.er fotograma del bloque → campo
            for i in np.nonzero(has)[0]:
                G[i] = Hraw[int(fr[i])] @ A[i]
            q = np.ones(n) if quality is None else np.array([quality.get(int(f), 1.0) for f in fr])
            c0, c1 = b0 - w0, min(n, b0 - w0 + BLOCK)                # muestras del bloque que se resuelven aquí
            m = c1 - c0
            P = np.full((m, 2 * K + 1, 4, 2), np.nan)
            Wt = np.zeros((m, 2 * K + 1))
            for di, d in enumerate(range(-K, K + 1)):
                j = np.arange(c0, c1); k = j + d
                v = (k >= 0) & (k < n)
                j, k = j[v], k[v]
                v2 = has[k] & (q[k] > 0)
                j, k = j[v2], k[v2]
                if not len(j):
                    continue
                Hj = np.einsum("nab,nbc->nac", G[k], Ai[j])           # calibración del vecino k llevada al fotograma j
                pr = np.einsum("nab,pb->npa", Hj, ph)
                z = pr[..., 2:3]
                good = (np.abs(z[..., 0]) > 1e-9).all(1)
                xy = pr[..., :2] / np.where(np.abs(z) > 1e-9, z, np.nan)
                P[j[good] - c0, di] = xy[good]
                Wt[j[good] - c0, di] = np.exp(-0.5 * (d * stride / fps / sigma_s) ** 2) * q[k[good]]
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)      # filas sin ningún vecino: NaN, se tratan abajo
                med = np.nanmedian(P, axis=1)                        # m,4,2
                dev = np.nanmean(np.linalg.norm(P - med[:, None], axis=-1), axis=-1)   # m,2K+1
            Wt = np.where(np.isfinite(dev) & (dev < OUTLIER_M), Wt, 0.0)
            wsum = Wt.sum(1)
            with np.errstate(all="ignore"):
                Pm = np.einsum("nd,ndpc->npc", Wt, np.nan_to_num(P)) / np.where(wsum > 0, wsum, np.nan)[:, None, None]
            # fotogramas sin vecinos que coincidan: se queda la mediana (o nada si no hubo ninguno)
            Pm_all[b0:b0 + m] = np.where(np.isfinite(Pm), Pm, med)
        # fotogramas intermedios (no procesados): interpolación de los puntos proyectados
        full = np.arange(int(fr_all[0]), int(fr_all[-1]) + 1)
        flat = pd.DataFrame(Pm_all.reshape(n_all, 8), index=fr_all).reindex(full).interpolate(limit_area="inside")
        for f, row in zip(full, flat.to_numpy()):
            if np.isfinite(row).all():
                out[int(f)] = cv2.getPerspectiveTransform(src, row.astype(np.float32).reshape(4, 2))
    return out


DRIFT_KMH = 5.0        # un punto fijo del césped que "se mueve" más rápido que esto: calibración que resbala


def drift(Hs: dict, flow: dict, meta: dict) -> dict[tuple[int, int], float]:
    """Velocidad aparente (km/h) de puntos fijos del césped entre dos fotogramas con movimiento de cámara medido.

    Un punto del fondo p en el fotograma f0 está en M·p en el f1 (flujo óptico). Si las dos calibraciones son
    coherentes con ese movimiento, H_f0(p) = H_f1(M·p): el punto no se mueve en el campo. Si no, todo lo que se ve en
    pantalla "se mueve" con él, y esa velocidad falsa se suma a la de cada jugador. Mediana sobre una rejilla de la
    mitad baja de la imagen (donde está el césped), solo puntos que caen dentro del campo.
    Devuelve {(f0, f1): km/h} para los pares con las dos calibraciones y el movimiento medido."""
    w, h, fps = meta["width"], meta["height"], meta["fps"]
    F, M, ok = flow["frames"].astype(int), flow["M"], flow["ok"].astype(bool)
    gx, gy = np.meshgrid(np.linspace(0.1, 0.9, 5) * w, np.linspace(0.45, 0.95, 4) * h)
    P = np.c_[gx.ravel(), gy.ravel(), np.ones(gx.size)]                 # n,3
    ks = [k for k in range(1, len(F)) if ok[k] and int(F[k - 1]) in Hs and int(F[k]) in Hs]
    out: dict[tuple[int, int], float] = {}
    if not ks:
        return out
    L, W_ = 105.0, 68.0
    for c0 in range(0, len(ks), 20000):
        kk = np.array(ks[c0:c0 + 20000])
        f0, f1 = F[kk - 1], F[kk]
        H0 = np.stack([Hs[int(f)] for f in f0]); H1 = np.stack([Hs[int(f)] for f in f1])
        with np.errstate(all="ignore"):
            q0 = np.einsum("kab,nb->kna", H0, P); X0 = q0[..., :2] / q0[..., 2:3]
            p1 = np.einsum("kab,nb->kna", M[kk], P); p1 = p1 / p1[..., 2:3]
            q1 = np.einsum("kab,knb->kna", H1, p1); X1 = q1[..., :2] / q1[..., 2:3]
            d = np.linalg.norm(X1 - X0, axis=-1)                             # k,n
        inside = (X0[..., 0] > -5) & (X0[..., 0] < L + 5) & (X0[..., 1] > -5) & (X0[..., 1] < W_ + 5) & np.isfinite(d)
        d = np.where(inside, d, np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(d, axis=1)
        enough = inside.sum(1) >= 5
        dt = (f1 - f0) / fps
        for a, b, m_, e, t in zip(f0, f1, med, enough, dt):
            if e and np.isfinite(m_):
                out[(int(a), int(b))] = float(m_ / t * 3.6)
    return out


def slipping_frames(drifts: dict, pad: int = 2, limit: float = DRIFT_KMH) -> set[int]:
    """Fotogramas donde la calibración resbala respecto al movimiento de la cámara (más un margen)."""
    bad: set[int] = set()
    for (f0, f1), v in drifts.items():
        if v > limit:
            bad.update(range(f0 - pad, f1 + pad + 1))
    return bad


ANCHOR_STEP_S = 0.5     # cada cuánto se puntúa una calibración cruda con las líneas del césped
ANCHOR_REACH_S = 10.0   # hasta dónde se lleva una calibración buena con el movimiento de cámara


def anchor_quality(video: Path, homs: pd.DataFrame, pitch, fps: float, step_s: float = ANCHOR_STEP_S) -> dict[int, float]:
    """Peso de cada calibración cruda según encaje con las líneas reales (calib_check.score_frame), cada step_s.

    En retransmisión, el modelo de puntos del campo acierta en las áreas y falla mucho en el centro (pocas referencias:
    círculo y línea de medio campo). Promediando todas, la mediana de una zona mala es mala. Con solo las que encajan
    (peso 1 si ≥ 0,30; 0,3 si ≥ 0,25) llevadas con el movimiento de cámara, en City–Liverpool las calibraciones malas
    en juego bajan del 27 al 12 %. Las no puntuadas pesan 0."""
    from .calib_check import score_frame
    cols = [f"h{i}" for i in range(9)]
    step = max(1, int(round(step_s * fps)))
    fr = homs["frame"].to_numpy(int)
    keys, last = [], -10 ** 9
    for f in np.sort(fr):
        if f - last >= step:
            keys.append(int(f)); last = f
    Hk = {int(r.frame): np.array([getattr(r, c) for c in cols], float).reshape(3, 3)
          for r in homs[homs["frame"].isin(keys)].itertuples()}
    cap = cv2.VideoCapture(str(video))
    q, cur, ok = {}, -1, False
    for f in keys:
        while cur < f:
            ok = cap.grab(); cur += 1
            if not ok:
                break
        if not ok:
            break
        ok2, img = cap.retrieve()
        if not ok2:
            continue
        s = score_frame(img, Hk[f], pitch)
        q[f] = 1.0 if (s or 0) >= 0.30 else 0.3 if (s or 0) >= 0.25 else 0.0
    cap.release()
    return {int(f): q.get(int(f), 0.0) for f in fr}
