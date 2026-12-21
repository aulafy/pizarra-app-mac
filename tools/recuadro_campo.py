"""Rehace el recuadro de las etiquetas YOLO-pose del campo con el criterio del modelo original: el recuadro cubre toda
la zona de césped del campo visible en la imagen (no solo los puntos visibles). Con los puntos visibles (≥ 4) se ajusta
la homografía campo→imagen, se proyecta una malla densa del campo y el recuadro es la parte que cae dentro de la imagen.
Fotogramas con < 4 puntos se descartan. Las imágenes se enlazan (no se copian).
Uso: .venv/bin/python tools/recuadro_campo.py <dataset entrada> <dataset salida>
"""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analytics.pipeline import PitchHomography  # noqa: E402
from analytics.profile import from_profile  # noqa: E402

V = PitchHomography(0.5, pitch=from_profile({"format": "f11", "length": 105.0, "width": 68.0})).vertices.astype(np.float32)
gx, gy = np.meshgrid(np.linspace(0, 105, 106), np.linspace(0, 68, 69))
G = np.c_[gx.ravel(), gy.ravel()].astype(np.float32)
src, dst = Path(sys.argv[1]), Path(sys.argv[2])
st = dict(ok=0, descartadas=0)
for lab in sorted(src.glob("labels/*/*.txt")):
    v = np.array(lab.read_text().split(), float)
    k = v[5:].reshape(-1, 3); vis = k[:, 2] > 0
    if vis.sum() < 4:
        st["descartadas"] += 1; continue
    H, _ = cv2.findHomography(V[vis], k[vis, :2].astype(np.float32), 0)
    if H is None:
        st["descartadas"] += 1; continue
    pr = np.c_[G, np.ones(len(G))] @ H.T
    q = pr[:, :2] / pr[:, 2:]
    inn = (pr[:, 2] > 0) & (q[:, 0] >= 0) & (q[:, 0] <= 1) & (q[:, 1] >= 0) & (q[:, 1] <= 1)
    if inn.sum() < 10:
        st["descartadas"] += 1; continue
    x1, y1 = q[inn].min(0); x2, y2 = q[inn].max(0)
    x1, y1 = max(0, x1 - .01), max(0, y1 - .01); x2, y2 = min(1, x2 + .01), min(1, y2 + .01)
    v[1:5] = [(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1]
    split = lab.parent.name
    (dst / "labels" / split).mkdir(parents=True, exist_ok=True); (dst / "images" / split).mkdir(parents=True, exist_ok=True)
    out = " ".join(str(int(x)) if i == 0 or (i >= 5 and (i - 5) % 3 == 2) else f"{x:.6f}" for i, x in enumerate(v))
    (dst / "labels" / split / lab.name).write_text(out + "\n")
    img = src / "images" / split / (lab.stem + ".jpg"); l = dst / "images" / split / img.name
    if not l.exists():
        l.symlink_to(img.resolve())
    st["ok"] += 1
print(src.name, st)
