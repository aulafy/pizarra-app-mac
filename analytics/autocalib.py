"""Calibración automática para vídeo de retransmisión o cámara táctica: PnLCalib en fotogramas clave.

1. tools/pnl_keyframes.py calibra un fotograma cada `every` (0,68 s por fotograma en un M4).
2. Aquí se descartan las calibraciones malas y se escribe homographies.csv para el análisis; metrics.py ya
   interpola y suaviza la homografía entre fotogramas clave (smooth_homographies).

Filtros (sin verdad de campo, comprobables en cualquier vídeo):
  - error de reproyección de PnLCalib por debajo de MAX_ERR_PX;
  - la cámara no se mueve de sitio: la posición estimada debe estar a menos de MAX_POS_M de la mediana
    (una cámara táctica o principal gira y hace zoom, pero no se desplaza);
  - un hueco de más de MAX_GAP_S sin calibración válida (primer plano, repetición) corta el segmento: no se
    interpola a través de él.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MAX_ERR_PX = 8.0
MAX_POS_M = 30.0        # solo lo absurdo: con zoom, PnLCalib confunde distancia y focal sin estropear el césped
MAX_INCOHERENT_M = 1.5  # diferencia con las calibraciones vecinas (±1 s) en la zona de juego de la imagen
MAX_GAP_S = 3.0


def _grid_projection(Hs, size=(1920, 1080)):
    w, h = size                                        # zona de juego de la imagen, proporcional a su tamaño real
    gx, gy = np.meshgrid(np.linspace(0.104 * w, 0.896 * w, 9), np.linspace(0.352 * h, 0.926 * h, 5))
    G = np.c_[gx.ravel(), gy.ravel(), np.ones(gx.size)]
    q = np.einsum("nij,mj->nmi", np.asarray(Hs), G)
    return q[..., :2] / q[..., 2:3]


def filter_keyframes(frames, Hs, errs, pos, fps: float, window_s: float = 2.0, size=(1920, 1080)) -> dict:
    """Descarta calibraciones malas. Medido en 10 min de cámara táctica: cuando la cámara se sitúa a más de 15 m
    de su posición habitual, la proyección es incoherente con sus vecinas (1,3-2,9 m); por debajo, ~0,4 m.
    Por eso el filtro principal es la COHERENCIA TEMPORAL de la proyección sobre el césped."""
    frames, Hs, errs, pos = map(np.asarray, (frames, Hs, errs, pos))
    med = np.median(pos, axis=0)
    max_err = MAX_ERR_PX * size[1] / 1080              # el error de reproyección escala con la resolución
    ok = (errs < max_err) & (np.linalg.norm(pos - med, axis=1) < MAX_POS_M)
    P = _grid_projection(Hs, size)
    incoherent = np.zeros(len(frames), bool)
    w = window_s * fps
    for _ in range(2):                                 # dos pasadas: la segunda ya sin los atípicos de la primera
        good = np.nonzero(ok & ~incoherent)[0]
        gf = frames[good]
        for i in np.nonzero(ok)[0]:
            # predicción = interpolación lineal entre la calibración válida anterior y la siguiente (no la mediana:
            # con la cámara girando deprisa la mediana va retrasada y se descartaban calibraciones buenas)
            lo = good[(gf < frames[i]) & (gf >= frames[i] - w)]
            hi = good[(gf > frames[i]) & (gf <= frames[i] + w)]
            if not len(lo) or not len(hi):
                continue
            a, b = lo[-1], hi[0]
            t = (frames[i] - frames[a]) / (frames[b] - frames[a])
            pred = (1 - t) * P[a] + t * P[b]
            incoherent[i] = np.median(np.linalg.norm(P[i] - pred, axis=1)) > MAX_INCOHERENT_M
    keep = ok & ~incoherent
    return dict(frames=frames[keep], H=Hs[keep], err=errs[keep], camera=med.tolist(),
                kept=int(keep.sum()), total=int(len(frames)), rejected_err=int((errs >= MAX_ERR_PX).sum()),
                rejected_pos=int(((errs < MAX_ERR_PX) & ~ok).sum()), rejected_incoherent=int((ok & incoherent).sum()))


def to_homographies(frames, Hs, fps: float) -> pd.DataFrame:
    """Filas (frame, segment, h0..h8) en el formato de output/<clip>/homographies.csv."""
    seg = np.cumsum(np.r_[0, np.diff(frames) > MAX_GAP_S * fps])
    rows = []
    for f, s, H in zip(frames, seg, Hs):
        H = H / H[2, 2]
        rows.append(dict(frame=int(f), segment=int(s), **{f"h{i}": float(v) for i, v in enumerate(H.flatten())}))
    return pd.DataFrame(rows)


def interp_error_m(frames, Hs, every_test: int, grid=None) -> dict:
    """Error de usar fotogramas clave cada `every_test`: se interpolan los intermedios (como metrics.py, por
    puntos de imagen proyectados) y se comparan con la calibración real de esos intermedios. En metros."""
    frames, Hs = np.asarray(frames), np.asarray(Hs)
    if grid is None:
        gx, gy = np.meshgrid(np.linspace(200, 1720, 9), np.linspace(380, 1000, 5))   # zona de juego de la imagen
        grid = np.c_[gx.ravel(), gy.ravel()]
    G = np.c_[grid, np.ones(len(grid))]

    def proj(H):
        q = G @ H.T
        return q[:, :2] / q[:, 2:3]
    step = np.median(np.diff(frames))
    key = frames[(frames - frames[0]) % every_test == 0]
    key_set = set(key.tolist())
    P = {int(f): proj(H) for f, H in zip(frames, Hs)}
    errs = []
    for f in frames:
        if f in key_set:
            continue
        lo = key[key < f]; hi = key[key > f]
        if not len(lo) or not len(hi) or hi[0] - lo[-1] > every_test + step:
            continue
        a, b = int(lo[-1]), int(hi[0])
        t = (f - a) / (b - a)
        est = (1 - t) * P[a] + t * P[b]
        errs.append(np.linalg.norm(est - P[int(f)], axis=1))
    e = np.concatenate(errs) if errs else np.array([np.nan])
    return dict(median_m=float(np.nanmedian(e)), p95_m=float(np.nanpercentile(e, 95)), n=len(errs))
