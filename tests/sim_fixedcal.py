"""Simulación de un móvil fijo en trípode: ¿cuánto error en metros deja la calibración de cámara fija?

Cámara a pie de banda en el medio campo, mirando al campo; gran angular con distorsión de barril.
El usuario marca puntos visibles con error de clic gaussiano. Se mide el error de posición sobre una
rejilla de todo el campo visible (donde estarían los pies de los jugadores).
Uso: .venv/bin/python tests/sim_fixedcal.py
"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analytics.fixedcal import FixedCamera, fit  # noqa: E402

W, H = 1920, 1080
LM = [(0, 0), (0, 68), (105, 0), (105, 68), (52.5, 0), (52.5, 68), (52.5, 34), (52.5, 24.85), (52.5, 43.15),
      (16.5, 13.84), (16.5, 54.16), (0, 13.84), (0, 54.16), (88.5, 13.84), (88.5, 54.16), (105, 13.84), (105, 54.16),
      (5.5, 24.84), (5.5, 43.16), (99.5, 24.84), (99.5, 43.16), (0, 24.84), (0, 43.16), (105, 24.84), (105, 43.16)]


def make_camera(height, back, hfov, k1, look=(52.5, 30.0)):
    C = np.array([52.5, 68.0 + back, height])
    f = (W / 2) / np.tan(np.radians(hfov) / 2)
    fwd = np.array([look[0], look[1], 0.0]) - C; fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 0, 1.0]); right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R = np.stack([right, down, fwd])
    rvec, _ = cv2.Rodrigues(R)
    return FixedCamera(W, H, f, k1, 0.0, list(rvec.ravel()), list((-R @ C).ravel()))


def visible(cam, XY, margin=20):
    """Dentro del encuadre de verdad: además, en la zona donde la distorsión es monótona (si no, puntos de fuera
    del campo de visión 'vuelven' a caer dentro de la imagen por el polinomio, cosa que no pasa en una lente real)."""
    q = cam.field_to_image(XY)
    R, _ = cv2.Rodrigues(np.asarray(cam.rvec, float))
    P = np.c_[XY, np.zeros(len(XY))] @ R.T + np.ravel(cam.tvec)
    r2 = (P[:, 0] ** 2 + P[:, 1] ** 2) / np.maximum(P[:, 2], 1e-6) ** 2
    mono = (1 + 3 * cam.k1 * r2 > 0.2) if cam.k1 < 0 else np.ones(len(XY), bool)
    return cam.in_front(XY) & mono & (q[:, 0] > margin) & (q[:, 0] < W - margin) & (q[:, 1] > margin) & (q[:, 1] < H - margin)


def trial(cam, n_pts, sigma, rng, distortion):
    lm = np.array(LM, float); v = visible(cam, lm); lm = lm[v]
    if len(lm) < n_pts:
        return None
    # el usuario elige puntos repartidos: los más alejados entre sí (greedy)
    idx = [int(np.argmin(lm[:, 1]))]
    while len(idx) < n_pts:
        d = np.min(np.linalg.norm(lm[:, None] - lm[idx][None], axis=2), axis=1); idx.append(int(np.argmax(d)))
    sel = lm[idx]
    uv = cam.field_to_image(sel) + rng.normal(0, sigma, (len(sel), 2))
    try:
        est = fit(np.c_[uv, sel], W, H, distortion=distortion)
    except ValueError:
        return None
    gx, gy = np.meshgrid(np.arange(0, 105.1, 2.5), np.arange(0, 68.1, 2.0))
    G = np.c_[gx.ravel(), gy.ravel()]; G = G[visible(cam, G, 0)]
    err = np.linalg.norm(est.image_to_field(cam.field_to_image(G)) - G, axis=1)
    far = G[:, 1] < 20
    return np.median(err), np.percentile(err, 95), np.percentile(err[far], 95) if far.any() else np.nan


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    print("altura m | HFOV | k1 | puntos | clic px | modela distorsión | mediana m | p95 m | p95 banda lejana m")
    for height, hfov in ((3, 110), (6, 100), (10, 90)):
        for k1 in (0.0, -0.08):
            cam = make_camera(height, 3, hfov, k1)
            nvis = visible(cam, np.array(LM, float)).sum()
            for n in (4, 6, 10, 14):
                if n > nvis:
                    continue
                for dist in (False, True):
                    if dist and n < 6:
                        continue
                    r = [trial(cam, n, 3.0, rng, dist) for _ in range(25)]
                    r = np.array([x for x in r if x is not None])
                    if not len(r):
                        print(height, hfov, k1, n, "sin solución"); continue
                    m = np.median(r, axis=0)
                    print(f"{height:>4} | {hfov} | {k1:+.2f} | {n:>2} ({nvis} vis) | 3 | {'sí' if dist else 'no'} | "
                          f"{m[0]:.2f} | {m[1]:.2f} | {m[2]:.2f}")


def trial_lines(cam, n_pts, n_line, sigma, rng):
    """n_pts puntos completos + n_line clics sueltos sobre líneas visibles (bandas, línea central, líneas de gol)."""
    lm = np.array(LM, float); lm = lm[visible(cam, lm)]
    idx = [int(np.argmin(lm[:, 1]))]
    while len(idx) < min(n_pts, len(lm)):
        d = np.min(np.linalg.norm(lm[:, None] - lm[idx][None], axis=2), axis=1); idx.append(int(np.argmax(d)))
    sel = lm[idx]
    rows = [np.r_[cam.field_to_image(p[None])[0] + rng.normal(0, sigma, 2), p] for p in sel]
    lines = [("y", 0.0), ("y", 68.0), ("x", 52.5), ("x", 0.0), ("x", 105.0), ("x", 16.5), ("x", 88.5)]
    cand = []
    for ax, val in lines:
        t = np.linspace(0, 105 if ax == "y" else 68, 60)
        P = np.c_[t, np.full(60, val)] if ax == "y" else np.c_[np.full(60, val), t]
        P = P[visible(cam, P)]
        cand += [(p, ax) for p in P]
    for k in rng.choice(len(cand), min(n_line, len(cand)), replace=False):
        p, ax = cand[k]
        uv = cam.field_to_image(p[None])[0] + rng.normal(0, sigma, 2)
        rows.append(np.r_[uv, np.nan, p[1]] if ax == "y" else np.r_[uv, p[0], np.nan])
    est = fit(np.array(rows), W, H, distortion=True)
    gx, gy = np.meshgrid(np.arange(0, 105.1, 2.5), np.arange(0, 68.1, 2.0))
    G = np.c_[gx.ravel(), gy.ravel()]; G = G[visible(cam, G, 0)]
    err = np.linalg.norm(est.image_to_field(cam.field_to_image(G)) - G, axis=1)
    return np.median(err), np.percentile(err, 95)
