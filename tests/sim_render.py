"""Prueba de extremo a extremo con imagen sintética: se renderiza el campo visto por un móvil en trípode
(líneas de 12 cm con su grosor en perspectiva, distorsión, césped con textura y luz desigual, 22 jugadores
con camisetas blancas y de color tapando líneas), se simulan 6 clics con error y se afina con los píxeles
de línea detectados. Error medido en metros sobre todo el campo visible.
Uso: .venv/bin/python tests/sim_render.py
"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sim_fixedcal as S  # noqa: E402
from analytics import fixedcal as FC  # noqa: E402


def render(cam, rng):
    img = np.zeros((S.H, S.W, 3), np.uint8)
    img[:] = (40, 120, 50)                                         # BGR césped
    yy, xx = np.mgrid[0:S.H, 0:S.W]
    stripes = ((xx // 140) % 2) * 12 + rng.normal(0, 6, (S.H, S.W))       # franjas de corte + grano
    light = 25 * np.sin(xx / 500.0) + 15 * (yy / S.H)
    img = np.clip(img.astype(float) + (stripes + light)[..., None] * np.array([0.4, 1.0, 0.5]), 0, 255).astype(np.uint8)
    img[: int(0.18 * S.H)] = (60, 60, 70)                         # fondo (gradas) arriba
    segs = [(P, None) for _, P in FC._segment_samples(0.05)]
    a = np.linspace(0, 2 * np.pi, 1500); segs.append((np.c_[52.5 + 9.15 * np.cos(a), 34 + 9.15 * np.sin(a)], None))
    for P, _ in segs:
        ok = cam.in_front(P) & S.visible(cam, P, -200)
        P = P[ok]
        if len(P) < 2:
            continue
        q = cam.field_to_image(P); q2 = cam.field_to_image(P + np.array([0.0, 0.12]))
        width = np.maximum(1, np.linalg.norm(q2 - q, axis=1))
        for i in range(len(q) - 1):
            if np.linalg.norm(q[i + 1] - q[i]) > 60:
                continue
            cv2.line(img, tuple(np.round(q[i]).astype(int)), tuple(np.round(q[i + 1]).astype(int)),
                     (225, 230, 230), int(round(width[i])), cv2.LINE_AA)
    # jugadores: rectángulos verticales de 1,8 m (la mitad con camiseta blanca)
    for k in range(22):
        XY = np.array([rng.uniform(5, 100), rng.uniform(3, 65)])
        if not S.visible(cam, XY[None], 0)[0]:
            continue
        foot = cam.field_to_image(XY[None])[0]
        head = cam.field_to_image(XY[None], Z=-1.8)[0] if cam.position[2] < 0 else cam.field_to_image(XY[None], Z=1.8)[0]
        h = max(4, abs(foot[1] - head[1])); w = max(2, h * 0.3)
        col = (235, 235, 235) if k % 2 else (30, 160, 230)
        cv2.rectangle(img, (int(foot[0] - w / 2), int(foot[1] - h)), (int(foot[0] + w / 2), int(foot[1] - 0.45 * h)), col, -1)
        cv2.rectangle(img, (int(foot[0] - w / 2), int(foot[1] - 0.45 * h)), (int(foot[0] + w / 2), int(foot[1])), (20, 20, 20), -1)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    return img


def error_m(cam, est):
    gx, gy = np.meshgrid(np.arange(0, 105.1, 2.5), np.arange(0, 68.1, 2.0))
    G = np.c_[gx.ravel(), gy.ravel()]; G = G[S.visible(cam, G, 0)]
    e = np.linalg.norm(est.image_to_field(cam.field_to_image(G)) - G, axis=1)
    return np.median(e), np.percentile(e, 95)


if __name__ == "__main__":
    rng = np.random.default_rng(5)
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    for h, fov in ((3, 110), (6, 100)):
        res0, res1 = [], []
        for trial in range(8):
            cam = S.make_camera(h, 3, fov, -0.08, look=(52.5 + rng.uniform(-5, 5), 30 + rng.uniform(-4, 4)))
            img = render(cam, rng)
            if out is not None and trial == 0:
                cv2.imwrite(str(out / f"render_{h}m.jpg"), img)
            lm = np.array(S.LM, float); lm = lm[S.visible(cam, lm)]
            idx = [int(np.argmin(lm[:, 1]))]
            while len(idx) < 6:
                d = np.min(np.linalg.norm(lm[:, None] - lm[idx][None], axis=2), axis=1); idx.append(int(np.argmax(d)))
            clicks = np.c_[cam.field_to_image(lm[idx]) + rng.normal(0, 3.0, (6, 2)), lm[idx]]
            est0 = FC.fit(clicks, S.W, S.H, distortion=False)
            px = FC.line_pixels(img)
            est1, info = FC.calibrate(clicks, px, S.W, S.H)
            res0.append(error_m(cam, est0)); res1.append(error_m(cam, est1))
            print(f"  {h} m prueba {trial}: solo clics {res0[-1][0]:.2f}/{res0[-1][1]:.2f} m -> afinado "
                  f"{res1[-1][0]:.2f}/{res1[-1][1]:.2f} m  (explica {info['explained']:.0%} de los px, arranque {info['start']})",
                  flush=True)
        a, b = np.median(res0, 0), np.median(res1, 0)
        print(f"ALTURA {h} m: solo 6 clics mediana {a[0]:.2f} m p95 {a[1]:.2f} m | con líneas mediana {b[0]:.2f} m p95 {b[1]:.2f} m")
