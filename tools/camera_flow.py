"""Mide el movimiento de cámara entre fotogramas (flujo óptico del fondo) y lo guarda en output/<clip>/camera_flow.npz.
Con él, metrics.compute estabiliza la calibración (analytics/stabilize.py). Uso: tools/camera_flow.py <clip>"""
import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analytics.stabilize import flow_pass, save  # noqa: E402

clip = sys.argv[1]
out = ROOT / "output" / clip
meta = json.loads((out / "meta.json").read_text())
video = ROOT / meta.get("video_path", f"uploads/{clip}.mp4")
dets = pd.read_csv(out / "detections.csv", usecols=["frame", "x1", "y1", "x2", "y2"])
t = time.time()
flow = flow_pass(video, dets, stride=int(meta.get("frame_stride", 2)))
save(flow, out / "camera_flow.npz")
print(f"movimiento de cámara: {len(flow['frames'])} fotogramas · medidos {flow['ok'].mean():.1%} · "
      f"puntos de fondo (mediana) {int(pd.Series(flow['inliers'][flow['ok']]).median()) if flow['ok'].any() else 0} · "
      f"{time.time() - t:.0f} s")
