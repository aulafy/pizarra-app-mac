"""Vista en directo de un análisis en curso: cada `--every` segundos toma el fotograma por el que va el análisis
(según su progreso), detecta jugadores/árbitros/balón con el mismo modelo Core ML y guarda una imagen anotada en
web/data/<clip>_live.jpg y su estado en web/data/<clip>_live.json. La página web/en-directo.html la muestra.

No toca el análisis: solo lee el vídeo y el progreso. Cuesta ~1 detección cada 2 s (un 5-10 % de velocidad).
Uso: .venv/bin/python tools/live_preview.py <clip> [--every 2]
"""
import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

p = argparse.ArgumentParser()
p.add_argument("clip")
p.add_argument("--every", type=float, default=2.0)
a = p.parse_args()

import logging  # noqa: E402
from ultralytics import YOLO  # noqa: E402
from ultralytics.utils import LOGGER  # noqa: E402
LOGGER.setLevel(logging.ERROR)

det = YOLO(str(ROOT / "models_coreml" / "player_1024.mlpackage"), task="detect")
video = ROOT / "uploads" / f"{a.clip}.mp4"
cap = cv2.VideoCapture(str(video))
n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); fps = cap.get(cv2.CAP_PROP_FPS) or 25
out_img = ROOT / "web" / "data" / f"{a.clip}_live.jpg"
out_js = ROOT / "web" / "data" / f"{a.clip}_live.json"
COL = {0: (255, 255, 255), 1: (0, 215, 255), 2: (120, 230, 160), 3: (40, 40, 240)}   # balón, portero, jugador, árbitro
NAMES = {0: "balón", 1: "portero", 2: "jugador", 3: "árbitro"}

while True:
    try:
        m = json.load(urllib.request.urlopen(f"http://localhost:8795/api/matches/{a.clip}", timeout=5))
    except Exception:  # noqa: BLE001
        time.sleep(a.every); continue
    if m.get("status") != "processing":
        out_js.write_text(json.dumps(dict(status=m.get("status"), stage=None, at=time.time())))
        print("El análisis ya no está en curso:", m.get("status")); break
    stage, prog = m.get("stage"), float(m.get("progress") or 0)
    f = int(min(n - 1, prog * n)) if stage == "analysis" else int((time.time() * fps) % n)
    cap.set(cv2.CAP_PROP_POS_FRAMES, f); ok, img = cap.read()
    if not ok:
        time.sleep(a.every); continue
    t0 = time.time()
    r = det.predict(img, imgsz=1024, conf=0.3, verbose=False)[0]
    ms = (time.time() - t0) * 1000
    counts = {}
    for (x1, y1, x2, y2), c, s in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int), r.boxes.conf.cpu().numpy()):
        col = COL.get(c, (200, 200, 200)); counts[NAMES.get(c, "?")] = counts.get(NAMES.get(c, "?"), 0) + 1
        if c == 0:
            cv2.circle(img, (int((x1 + x2) / 2), int((y1 + y2) / 2)), 10, col, 2)
        else:
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), col, 2)
            cv2.ellipse(img, (int((x1 + x2) / 2), int(y2)), (int((x2 - x1) * .6), 6), 0, 0, 360, col, 2)
    cv2.imwrite(str(out_img), cv2.resize(img, (1280, 720)), [cv2.IMWRITE_JPEG_QUALITY, 82])
    out_js.write_text(json.dumps(dict(status="processing", stage=stage, progress=prog, frame=f, time_s=f / fps,
                                      counts=counts, ms=round(ms), at=time.time()), ensure_ascii=False))
    time.sleep(max(0.0, a.every - (time.time() - t0)))
