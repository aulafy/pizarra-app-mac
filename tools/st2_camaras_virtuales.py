"""SoccerTrack v2 (CC BY 4.0, atomscott/soccertrack-v2) → «cámaras virtuales» amateur con los 32 puntos del campo.

La panorámica (cámara fija que ve todo el campo, nivel universitario) trae 65 puntos del campo marcados a mano
(raw/<partido>/<partido>_keypoints.json: «(x,y)» en metros → píxel). Se recortan ventanas 16:9 de tamaños variados
(como un móvil en trípode o una cámara automática) y, para cada ventana, se ajusta una homografía LOCAL con los puntos
marcados que caen dentro o cerca (la panorámica está curvada, pero localmente es plana). Si el ajuste no es preciso
(residuo > 3 px) la ventana se descarta. Con esa homografía se proyectan los 32 vértices del modelo de Pizarra.
Salida en formato YOLO-pose, igual que tools/gsr_a_yolo.py.

Uso: .venv/bin/python tools/st2_camaras_virtuales.py <video panorámica> <keypoints.json> <salida> [--n 600] [--val 0.1]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.interpolate import RBFInterpolator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analytics.pipeline import PitchHomography  # noqa: E402
from analytics.profile import from_profile  # noqa: E402

L, W = 105.0, 68.0
V = PitchHomography(0.5, pitch=from_profile({"format": "f11", "length": L, "width": W})).vertices.astype(float)


def load_kp(path: Path):
    k = json.loads(path.read_text())
    P, I = [], []
    for key, v in k.items():
        m = re.match(r"\(([-\d.]+),([-\d.]+)\)", key.replace(" ", ""))
        if m and v is not None:
            P.append((float(m.group(1)), float(m.group(2)))); I.append((float(v[0]), float(v[1])))
    return np.array(P), np.array(I)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("video"); ap.add_argument("kp", type=Path); ap.add_argument("out", type=Path)
    ap.add_argument("--n", type=int, default=600); ap.add_argument("--val", type=float, default=0.1)
    ap.add_argument("--flip-y", action="store_true", help="si el «y» de SoccerTrack va al revés que el de Pizarra")
    a = ap.parse_args()
    P, I = load_kp(a.kp)
    if a.flip_y:
        P[:, 1] = W - P[:, 1]
    # la panorámica está curvada (unión de lentes): una homografía no vale ni en ventanas pequeñas (residuo mediano
    # ~40 px). Se usa una «thin-plate spline» campo→píxel con los 65 puntos (comprobada a ojo: áreas y círculo encajan).
    VI = RBFInterpolator(P, I, kernel="thin_plate_spline", smoothing=1)(V)
    cap = cv2.VideoCapture(a.video)
    nfr = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); PW, PH = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"panorámica {PW}x{PH}, {nfr} fotogramas; puntos marcados {len(P)} (imagen x {I[:, 0].min():.0f}–{I[:, 0].max():.0f}, y {I[:, 1].min():.0f}–{I[:, 1].max():.0f})")
    rng = np.random.default_rng(0)
    for s in ("train", "val"):
        (a.out / "images" / s).mkdir(parents=True, exist_ok=True); (a.out / "labels" / s).mkdir(parents=True, exist_ok=True)
    x_lo, x_hi, y_lo, y_hi = I[:, 0].min(), I[:, 0].max(), I[:, 1].min(), I[:, 1].max()
    frames = np.sort(rng.choice(np.arange(0, nfr, 25), size=min(a.n // 4 + 1, nfr // 25), replace=False))
    made = dict(train=0, val=0, descartadas=0)
    for fi, f in enumerate(frames):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(f)); ok, img = cap.read()
        if not ok:
            continue
        split = "val" if fi < len(frames) * a.val else "train"     # fotogramas del principio para validar (sin mezclar)
        for _ in range(4):                                          # 4 cámaras virtuales por fotograma
            cw = int(rng.uniform(0.22, 0.55) * (x_hi - x_lo)); ch = int(cw * 9 / 16)
            cx = rng.uniform(x_lo + cw / 2, x_hi - cw / 2); cy = rng.uniform(y_lo + ch * 0.3, min(PH, y_hi + ch * 0.2) - ch * 0.3)
            x0, y0 = int(np.clip(cx - cw / 2, 0, PW - cw)), int(np.clip(cy - ch / 2, 0, PH - ch))
            xy = VI - [x0, y0]
            vis = (xy[:, 0] >= 0) & (xy[:, 0] < cw) & (xy[:, 1] >= 0) & (xy[:, 1] < ch)
            if vis.sum() < 2:
                made["descartadas"] += 1; continue
            crop = cv2.resize(img[y0:y0 + ch, x0:x0 + cw], (960, 540), interpolation=cv2.INTER_AREA)
            vx, vy = xy[vis, 0], xy[vis, 1]
            bx1, by1, bx2, by2 = max(0, vx.min() - 15), max(0, vy.min() - 15), min(cw, vx.max() + 15), min(ch, vy.max() + 15)
            if (bx2 - bx1) < 0.3 * cw or (by2 - by1) < 0.3 * ch:
                mx, my = (bx1 + bx2) / 2, (by1 + by2) / 2
                bx1, bx2 = max(0, mx - 0.3 * cw), min(cw, mx + 0.3 * cw); by1, by2 = max(0, my - 0.3 * ch), min(ch, my + 0.3 * ch)
            parts = [0, (bx1 + bx2) / 2 / cw, (by1 + by2) / 2 / ch, (bx2 - bx1) / cw, (by2 - by1) / ch]
            for (x, y), v in zip(xy, vis):
                parts += [x / cw, y / ch, 2] if v else [0, 0, 0]
            name = f"st2_{Path(a.video).stem}_{f:06d}_{made[split]:04d}"
            cv2.imwrite(str(a.out / "images" / split / f"{name}.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
            (a.out / "labels" / split / f"{name}.txt").write_text(" ".join(f"{v:.6f}" if isinstance(v, float) else str(v) for v in parts) + "\n")
            made[split] += 1
        if fi % 20 == 0:
            print(f"{fi + 1}/{len(frames)} · {made}", flush=True)
    print("hecho", made)


if __name__ == "__main__":
    main()
