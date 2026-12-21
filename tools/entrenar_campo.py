"""Reentreno del modelo de puntos del campo (32 puntos, YOLO-pose) desde el actual, con un dataset en formato YOLO
(p. ej. tools/gsr_a_yolo.py). Reproducible: guarda run.json con dataset, ajustes, semilla y versión del código.
Puerta de entrada (docs/ARQUITECTURA_DATOS_ENTRENAMIENTO.md §6): tests/eval_gsr.py (secuencias de validación de GSR),
tests/eval_circle_bias.py (vídeo amateur, razón ≈ 1,0) y la evaluación federada con puntos de clubes.
Uso: .venv/bin/python tools/entrenar_campo.py <data.yaml> <nombre> [--epochs 6] [--freeze 10] [--batch 8]
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
ap = argparse.ArgumentParser(); ap.add_argument("data"); ap.add_argument("name")
ap.add_argument("--epochs", type=int, default=6); ap.add_argument("--freeze", type=int, default=10)
ap.add_argument("--batch", type=int, default=8); ap.add_argument("--imgsz", type=int, default=640)
a = ap.parse_args()
from ultralytics import YOLO  # noqa: E402
from analytics.pipeline import PITCH_MODEL  # noqa: E402
run_dir = ROOT / "runs" / "campo"
info = dict(data=str(Path(a.data).resolve()), name=a.name, base=str(PITCH_MODEL), epochs=a.epochs, freeze=a.freeze,
            batch=a.batch, imgsz=a.imgsz, seed=0, started=time.strftime("%Y-%m-%d %H:%M"),
            commit=subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip())
(run_dir / a.name).mkdir(parents=True, exist_ok=True)
(run_dir / a.name / "run.json").write_text(json.dumps(info, indent=1))
m = YOLO(str(PITCH_MODEL))
# aumentos pensados para cámaras amateur: color/brillo (césped seco, sol), escala, sin mosaico (rompe la geometría)
m.train(data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device="mps", freeze=a.freeze, seed=0,
        project=str(run_dir), name=a.name, exist_ok=True, workers=2, plots=False, mosaic=0.0, fliplr=0.5,
        hsv_h=0.02, hsv_s=0.5, hsv_v=0.4, scale=0.3, translate=0.1, degrees=0.0, patience=0)
info["finished"] = time.strftime("%Y-%m-%d %H:%M")
(run_dir / a.name / "run.json").write_text(json.dumps(info, indent=1))
print("modelo:", run_dir / a.name / "weights" / "best.pt")
