"""Certificado de posición con SN-GSR: Pizarra completa (análisis entero de la secuencia) frente a la verdad del terreno.

Tras `analyze.py uploads/<clip>.mp4` sobre una secuencia GSR (imágenes 000001.jpg… → vídeo a 25 fps), se empareja cada
jugador de GSR con la detección de Pizarra que más se le solapa en ese fotograma (IoU ≥ 0,3) y se compara la posición
de Pizarra en el campo (tracks.csv) con la real (bbox_pitch). Orientación del campo: la mejor de las cuatro simetrías
para toda la secuencia. Solo fotogramas con calibración válida de Pizarra (los demás no dan cifras en la app).
Uso: .venv/bin/python tests/eval_gsr_full.py <clip> <Labels-GameState.json> [real_frames.json]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
clip, labp = sys.argv[1], Path(sys.argv[2])
REAL = set(json.loads(Path(sys.argv[3]).read_text())) if len(sys.argv) > 3 else None   # números de imagen reales (1…)
out = ROOT / "output" / clip
det = pd.read_csv(out / "detections.csv", usecols=["frame", "track_id", "cls", "x1", "y1", "x2", "y2"])
det = det[det["cls"].isin([1, 2])]
tr = pd.read_csv(out / "tracks.csv", usecols=["frame", "track_id", "x", "y", "estimated"])
tr = tr[~tr["estimated"].astype(bool)].dropna(subset=["x", "y"]).set_index(["frame", "track_id"])
meta = json.loads((out / "meta.json").read_text())
L = (meta.get("profile") or {}).get("length") or 105.0
W = (meta.get("profile") or {}).get("width") or 68.0
d = json.loads(labp.read_text())
fidx = {im["image_id"]: int(Path(im["file_name"]).stem) - 1 for im in d["images"]}
det_by = {f: g for f, g in det.groupby("frame")}


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x2 - x1) * max(0, y2 - y1)
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


pairs, gt_total = [], 0
for an in d["annotations"]:
    if an.get("supercategory") != "object" or not an.get("bbox_pitch") or an["attributes"].get("role") not in ("player", "goalkeeper"):
        continue
    f = fidx.get(an["image_id"])
    if REAL is not None and (f is None or f + 1 not in REAL):
        continue
    gt_total += 1
    if f not in det_by:
        continue
    bi = an["bbox_image"]; gb = (bi["x"], bi["y"], bi["x"] + bi["w"], bi["y"] + bi["h"])
    best, bt = 0.3, None
    for r in det_by[f].itertuples():
        v = iou(gb, (r.x1, r.y1, r.x2, r.y2))
        if v > best:
            best, bt = v, int(r.track_id)
    if bt is None or (f, bt) not in tr.index:
        continue
    pp = tr.loc[(f, bt)]
    pp = pp.iloc[0] if isinstance(pp, pd.DataFrame) else pp
    pairs.append((float(pp["x"]), float(pp["y"]), an["bbox_pitch"]["x_bottom_middle"] + L / 2, an["bbox_pitch"]["y_bottom_middle"] + W / 2))
P = np.array(pairs)
best = None
for fx in (0, 1):
    for fy in (0, 1):
        tx = L - P[:, 2] if fx else P[:, 2]; ty = W - P[:, 3] if fy else P[:, 3]
        e = np.hypot(P[:, 0] - tx, P[:, 1] - ty)
        if best is None or np.median(e) < np.median(best):
            best = e
print(f"{clip}: {len(P)} posiciones comparadas de {gt_total} jugadores-fotograma de GSR ({100 * len(P) / max(1, gt_total):.0f} % con dato de Pizarra)")
print(f"  error de posición: mediana {np.median(best):.2f} m · p90 {np.percentile(best, 90):.2f} m · < 1 m {100 * (best < 1).mean():.0f} % · "
      f"< 2 m {100 * (best < 2).mean():.0f} % · < 5 m {100 * (best < 5).mean():.0f} %")
