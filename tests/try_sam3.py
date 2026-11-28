"""Prueba de SAM 3 (seguimiento con recuadro) frente al detector: calidad y velocidad en este Mac.

Sigue a un jugador desde un recuadro inicial durante N fotogramas y compara el recuadro final con el del detector
(IoU). Mismo examen que se hizo con SAM 2.1 tiny (0,9 fps en un MacBook Air M4). Necesita haber aceptado la licencia
de facebook/sam3 en Hugging Face y `hf auth login`.
Uso: .venv/bin/python tests/try_sam3.py [--model facebook/sam3] [--frames 49]
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser(); p.add_argument("--model", default="facebook/sam3"); p.add_argument("--frames", type=int, default=49)
p.add_argument("--video", default=str(ROOT / "uploads" / "p20261124_043559_e2b6.mp4"))
p.add_argument("--start", type=int, default=3000); p.add_argument("--box", default="673,296,703,367")
p.add_argument("--truth", default="312,281,336,357", help="recuadro del detector en el último fotograma")
a = p.parse_args()
dev = "mps" if torch.backends.mps.is_available() else "cpu"
if "sam3" in a.model:
    from transformers import Sam3TrackerVideoModel as M, Sam3TrackerVideoProcessor as P
else:
    from transformers import Sam2VideoModel as M, Sam2VideoProcessor as P
t0 = time.time()
model = M.from_pretrained(a.model).to(dev, dtype=torch.float32).eval(); proc = P.from_pretrained(a.model)
print(f"modelo {a.model} cargado en {time.time() - t0:.1f} s", flush=True)
cap = cv2.VideoCapture(a.video); cap.set(cv2.CAP_PROP_POS_FRAMES, a.start)
frames = []
for _ in range(a.frames + 1):
    ok, f = cap.read()
    if not ok:
        break
    frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
sess = proc.init_video_session(video=frames, inference_device=dev, dtype=torch.float32)
proc.add_inputs_to_inference_session(inference_session=sess, frame_idx=0, obj_ids=[1],
                                     input_boxes=[[[float(v) for v in a.box.split(",")]]])
t0 = time.time(); n = 0; last = None
with torch.no_grad():
    for out in model.propagate_in_video_iterator(sess, start_frame_idx=0):
        last = proc.post_process_masks([out.pred_masks], original_sizes=[list(frames[0].shape[:2])], binarize=True)[0]
        n += 1
dt = time.time() - t0
ys, xs = np.where(last[0, 0].cpu().numpy())
if len(xs):
    b = [xs.min(), ys.min(), xs.max(), ys.max()]
    t = [float(v) for v in a.truth.split(",")]
    ix = max(0, min(b[2], t[2]) - max(b[0], t[0])); iy = max(0, min(b[3], t[3]) - max(b[1], t[1]))
    iou = ix * iy / ((b[2] - b[0]) * (b[3] - b[1]) + (t[2] - t[0]) * (t[3] - t[1]) - ix * iy)
    print(f"{n} fotogramas en {dt:.1f} s = {n / dt:.2f} fps · recuadro final {b} · detector {t} · IoU {iou:.2f}")
else:
    print(f"{n} fotogramas en {dt:.1f} s = {n / dt:.2f} fps · perdió al jugador (máscara vacía)")
