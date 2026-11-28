"""Examen de calibración con SoccerNet Game State Reconstruction (SN-GSR-2025, GPL-3.0, Hugging Face).

Cada fotograma de GSR trae los jugadores con su recuadro en la imagen y su posición real en el campo (metros, centro
del campo en el origen). Pizarra calibra el fotograma solo (modelo de puntos del campo + homografía, lo mismo que la
evaluación federada), proyecta el pie de cada jugador al campo y se mide el error en metros. Como la orientación del
campo es ambigua (lado de la cámara), se toma la mejor de las cuatro simetrías por fotograma.
Es vídeo de televisión, no amateur: sirve como examen grande de la calibración, no como certificado amateur.

Uso: .venv/bin/python tests/eval_gsr.py <carpeta con SNGS-*/Labels-GameState.json e img1/> [--model ruta]
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
p = argparse.ArgumentParser(); p.add_argument("folder", type=Path); p.add_argument("--model", default=None)
p.add_argument("--imgsz", type=int, default=640); p.add_argument("--circlefix", action="store_true"); p.add_argument("--border", action="store_true"); a = p.parse_args()

import supervision as sv  # noqa: E402
from ultralytics import YOLO  # noqa: E402
from analytics.pipeline import COREML_DIR, PitchHomography  # noqa: E402
from analytics.profile import from_profile  # noqa: E402

mpath = a.model or str(COREML_DIR / "pitch_640.mlpackage")
model = YOLO(mpath, task="pose")
pitch = from_profile({"format": "f11", "length": 105, "width": 68})
L, W = pitch.length, pitch.width
frames = cal = 0
errs, per_frame = [], []
for lab in sorted(a.folder.glob("SNGS-*/Labels-GameState.json")):
    d = json.loads(lab.read_text())
    imgs = {im["image_id"]: im for im in d["images"]}
    by_img = {}
    for an in d["annotations"]:
        if an.get("supercategory") == "object" and an.get("bbox_pitch") and an["attributes"].get("role") in ("player", "goalkeeper"):
            by_img.setdefault(an["image_id"], []).append(an)
    for iid, im in imgs.items():
        f = lab.parent / "img1" / im["file_name"]
        if not f.exists() or iid not in by_img:
            continue
        img = cv2.imread(str(f))
        frames += 1
        kp = sv.KeyPoints.from_ultralytics(model(img, verbose=False, imgsz=a.imgsz)[0])
        H = None
        if len(kp.xy):
            conf = kp.confidence[0] if kp.confidence is not None else np.ones(len(kp.xy[0]))
            pts = kp.xy[0]
            if a.border:
                from analytics.circlefix import drop_border
                conf = drop_border(pts, conf, (img.shape[1], img.shape[0]))
            if a.circlefix:
                from analytics.circlefix import refine
                pts = refine(img, pts, conf)
            H = PitchHomography(0.5, pitch=pitch)._estimate(pts, conf, (img.shape[1], img.shape[0]))
        if H is None:
            continue
        H = np.asarray(H, float)
        feet = np.array([[an["bbox_image"]["x_center"], an["bbox_image"]["y"] + an["bbox_image"]["h"]] for an in by_img[iid]])
        true = np.array([[an["bbox_pitch"]["x_bottom_middle"] + L / 2, an["bbox_pitch"]["y_bottom_middle"] + W / 2] for an in by_img[iid]])
        q = np.c_[feet, np.ones(len(feet))] @ H.T
        q = q[:, :2] / q[:, 2:3]
        best = None
        for fx in (False, True):
            for fy in (False, True):
                t = true.copy()
                if fx:
                    t[:, 0] = L - t[:, 0]
                if fy:
                    t[:, 1] = W - t[:, 1]
                e = np.hypot(*(q - t).T)
                if best is None or np.median(e) < np.median(best):
                    best = e
        cal += 1
        errs.extend(best.tolist()); per_frame.append(float(np.median(best)))
e = np.array(errs) if errs else np.array([np.inf])
pf = np.array(per_frame) if per_frame else np.array([np.inf])
print(f"modelo {Path(mpath).name}: {frames} fotogramas · calibra {cal} ({100 * cal / max(1, frames):.0f} %)")
print(f"  error por jugador: mediana {np.median(e):.2f} m · < 1 m {100 * (e < 1).mean():.0f} % · < 2 m {100 * (e < 2).mean():.0f} % · "
      f"< 5 m {100 * (e < 5).mean():.0f} % ({len(errs)} jugadores)")
print(f"  por fotograma: mediana {np.median(pf):.2f} m · fotogramas con mediana < 2 m {100 * (pf < 2).mean():.0f} % de los calibrados")
