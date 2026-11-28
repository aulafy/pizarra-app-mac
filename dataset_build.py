"""Añade un partido al dataset de calibración (web/dataset).

- Elige ~N fotogramas repartidos por el vídeo, con líneas blancas visibles.
- Mide el movimiento de cámara si no existe (output/<clip>/camera.npz), para propagar correcciones.
- Si el partido ya tiene calibración (output/<clip>/homs_final.npz), la usa como propuesta.

Uso: .venv/bin/python dataset_build.py <clip> --video <ruta> [--n 75]
"""
import argparse
import json
import warnings
from pathlib import Path

import cv2
import numpy as np

warnings.filterwarnings("ignore")
from analytics import camera, dataset  # noqa: E402

ROOT = Path(__file__).parent

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("clip")
    p.add_argument("--video", required=True)
    p.add_argument("--n", type=int, default=75)
    p.add_argument("--relaxed", action="store_true", help="césped gastado o poco saturado")
    a = p.parse_args()
    out = ROOT / "output" / a.clip
    out.mkdir(parents=True, exist_ok=True)
    meta_p = out / "meta.json"
    if not meta_p.exists():
        cap = cv2.VideoCapture(a.video)
        meta = dict(video=Path(a.video).name, fps=cap.get(cv2.CAP_PROP_FPS), width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                    height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        cap.release()
        meta_p.write_text(json.dumps(meta, indent=2))
    cam = out / "camera.npz"
    if not cam.exists():
        print("Midiendo el movimiento de cámara…", flush=True)
        kp_xy, kp_conf, M, ok = camera.camera_pass(a.video, None, {}, "cpu")
        np.savez_compressed(cam, kp_xy=kp_xy, kp_conf=kp_conf, M=M, ok=ok)
    print("Eligiendo fotogramas…", flush=True)
    frames = dataset.select_frames(a.video, a.n, relaxed=a.relaxed)
    added = dataset.add_clip(a.clip, a.video, frames, out / "homs_final.npz")
    items = [x for x in dataset.load() if x["clip"] == a.clip]
    print(f"{a.clip}: {added} fotogramas nuevos; {sum(x['status'] == 'proposed' for x in items)} con propuesta, "
          f"{sum(x['status'] == 'pending' for x in items)} sin propuesta")
