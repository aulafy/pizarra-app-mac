"""¿Pone el modelo de puntos del campo los puntos 30/31 dentro del círculo central también en vídeo amateur?

Sin verdad del terreno: en los fotogramas donde el modelo ve el círculo (30, 31 y algún punto de la línea central con
confianza), se busca la línea blanca del círculo a lo largo de la recta 30–31 (analytics/circlefix.py) y se mide la
razón «distancia real al centro / distancia que da el modelo». 1,0 = bien puesto; en SN-GSR (TV) sale ~1,6–1,8.
Uso: .venv/bin/python tests/eval_circle_bias.py <vídeo o carpeta de imágenes> [--n 120]
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
p = argparse.ArgumentParser(); p.add_argument("src", type=Path); p.add_argument("--n", type=int, default=120); p.add_argument("--model", default=None); a = p.parse_args()
import supervision as sv  # noqa: E402
from ultralytics import YOLO  # noqa: E402
from analytics.circlefix import refine  # noqa: E402
from analytics.pipeline import COREML_DIR  # noqa: E402

model = YOLO(a.model or str(COREML_DIR / "pitch_640.mlpackage"), task="pose")
if a.src.is_dir():
    files = sorted(f for f in a.src.rglob("*.jpg") if not f.name.startswith("._"))
    frames = (cv2.imread(str(f)) for f in files[:: max(1, len(files) // a.n)])
else:
    cap = cv2.VideoCapture(str(a.src)); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    def gen():
        for f in np.linspace(0, n - 1, a.n).astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(f)); ok, img = cap.read()
            if ok:
                yield img
    frames = gen()
ratios, seen = [], 0
for img in frames:
    if img is None:
        continue
    r = model(img, verbose=False, imgsz=640)[0]                  # sin supervision: su versión cambia entre máquinas
    if r.keypoints is None or not len(r.keypoints.xy) or r.keypoints.conf is None:
        continue
    xy, cf = r.keypoints.xy[0].cpu().numpy(), r.keypoints.conf[0].cpu().numpy()
    if cf[30] < 0.5 or cf[31] < 0.5 or max(cf[13], cf[14], cf[15], cf[16]) < 0.5:
        continue
    seen += 1
    new = refine(img, xy, cf)
    mid = (xy[30] + xy[31]) / 2
    for k in (30, 31):
        r0, r1 = np.linalg.norm(xy[k] - mid), np.linalg.norm(new[k] - mid)
        if r0 > 5 and not np.allclose(new[k], xy[k]):
            ratios.append(r1 / r0)
r = np.array(ratios)
print(f"{a.src.name}: {seen} fotogramas con el círculo a la vista · {len(r)} puntos corregidos")
if len(r):
    print(f"  razón distancia real / del modelo: mediana {np.median(r):.2f} · p25 {np.percentile(r, 25):.2f} · p75 {np.percentile(r, 75):.2f}"
          f" · > 1,3 en el {100 * (r > 1.3).mean():.0f} %")
