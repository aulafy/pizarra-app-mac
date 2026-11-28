"""Compara modelos de puntos del campo en fotogramas de partidos: ¿cuántos dan una homografía que casa con las líneas?

Para cada fotograma muestreado: modelo → puntos clave → homografía (PitchHomography._estimate, con el perfil del
partido) → calib_check.score_frame. Informa de: con homografía, válidos (≥ 0,30), buenos (≥ 0,45), mediana.
Uso: .venv/bin/python tools/eval_pitch_model.py --clips ID [ID…] [--weights a.pt b.pt] [--every-s 4]
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import supervision as sv
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analytics.calib_check import score_frame  # noqa: E402
from analytics.pipeline import PITCH_MODEL, PitchHomography  # noqa: E402
from analytics.profile import from_meta, from_profile  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--clips", nargs="+", required=True); ap.add_argument("--weights", nargs="+", default=[str(PITCH_MODEL)])
ap.add_argument("--every-s", type=float, default=4.0); ap.add_argument("--conf", type=float, default=0.5)
a = ap.parse_args()
models = {w: YOLO(w) for w in a.weights}
for clip in a.clips:
    mp = ROOT / "output" / clip / "meta.json"
    meta = json.loads(mp.read_text()) if mp.exists() else {}
    pitch = from_meta(meta) if meta else from_profile({"format": "f11"})
    video = ROOT / "uploads" / f"{clip}.mp4"
    cap = cv2.VideoCapture(str(video)); fps = cap.get(cv2.CAP_PROP_FPS) or 25; n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = list(range(0, n, max(1, int(a.every_s * fps))))
    res = {w: [] for w in models}
    for f in frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f); ok, img = cap.read()
        if not ok:
            continue
        for w, m in models.items():
            kp = sv.KeyPoints.from_ultralytics(m(img, imgsz=640, verbose=False, device="mps")[0])
            H = None
            if len(kp.xy):
                hom = PitchHomography(a.conf, pitch=pitch)
                c = kp.confidence[0] if kp.confidence is not None else np.ones(len(kp.xy[0]))
                H = hom._estimate(kp.xy[0], c, (img.shape[1], img.shape[0]))
            s = score_frame(img, H, pitch) if H is not None else None
            res[w].append(-1 if s is None else s)
    for w, v in res.items():
        v = np.array(v); has = v >= 0
        print(f"{clip} · {Path(w).parent.parent.name if 'runs' in w else 'original'}: fotogramas {len(v)} · con homografía "
              f"{100 * has.mean():.0f} % · válidos (≥0,30) {100 * (v >= 0.30).mean():.0f} % · buenos (≥0,45) "
              f"{100 * (v >= 0.45).mean():.0f} % · mediana {np.median(v[has]) if has.any() else float('nan'):.2f}", flush=True)
