"""Huella visual de cada jugador seguido (tramo ya unido): media de embeddings SigLIP de varios recortes del torso.

Se eligen hasta K recortes por tramo, repartidos en el tiempo y entre las cajas más grandes (más detalle).
Salida: output/<clip>/reid_embed.npz con track_id, embedding normalizado y número de recortes.
Uso: .venv/bin/python tools/reid_embed.py <clip> [--k 6]
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser()
p.add_argument("clip"); p.add_argument("--k", type=int, default=6); p.add_argument("--min-frames", type=int, default=6)
a = p.parse_args()

from transformers import AutoProcessor, SiglipVisionModel  # noqa: E402

out = ROOT / "output" / a.clip
dets = pd.read_csv(out / "detections.csv", usecols=["frame", "track_id", "cls", "x1", "y1", "x2", "y2"])
dets = dets[dets["cls"].isin([1, 2])]                     # porteros y jugadores
dets["h"] = dets["y2"] - dets["y1"]
cnt = dets.groupby("track_id").size()
dets = dets[dets["track_id"].isin(cnt.index[cnt >= a.min_frames])]

# hasta K recortes por tramo: se divide el tramo en K partes y en cada una se toma la caja más alta
picks = []
for tid, g in dets.groupby("track_id"):
    g = g.sort_values("frame")
    for idx in np.array_split(np.arange(len(g)), min(a.k, len(g))):   # posiciones (pandas 3 no parte DataFrames)
        part = g.iloc[idx]
        picks.append(part.loc[part["h"].idxmax()])
picks = pd.DataFrame(picks).sort_values("frame")
print(f"{picks['track_id'].nunique()} tramos · {len(picks)} recortes", flush=True)

dev = "mps" if torch.backends.mps.is_available() else "cpu"
model = SiglipVisionModel.from_pretrained("google/siglip-base-patch16-224").to(dev).eval()
proc = AutoProcessor.from_pretrained("google/siglip-base-patch16-224")
cap = cv2.VideoCapture(str(ROOT / "uploads" / f"{a.clip}.mp4"))
crops, owners, t0 = [], [], time.time()
emb_sum, emb_n = {}, {}


def flush():
    if not crops:
        return
    with torch.no_grad():
        x = proc(images=crops, return_tensors="pt").to(dev)
        e = model(**x).pooler_output
        e = torch.nn.functional.normalize(e, dim=1).cpu().numpy()
    for o, v in zip(owners, e):
        emb_sum[o] = emb_sum.get(o, 0) + v; emb_n[o] = emb_n.get(o, 0) + 1
    crops.clear(); owners.clear()


# lectura secuencial: grab() sin decodificar a imagen en los fotogramas que no hacen falta (saltar con
# CAP_PROP_POS_FRAMES en un vídeo largo cuesta ~0,1 s por salto)
cur, got, img = -1, -1, None
for i, r in enumerate(picks.itertuples()):
    target = int(r.frame)
    while cur < target:
        if not cap.grab():
            break
        cur += 1
    if cur != target:
        break
    if got != target:
        ok, img = cap.retrieve(); got = target
        if not ok:
            img = None
    if img is None:
        continue
    x1, y1, x2, y2 = (max(0, int(v)) for v in (r.x1, r.y1, r.x2, r.y2))
    h = y2 - y1
    crop = img[y1:y1 + max(8, int(h * 0.75)), x1:max(x1 + 4, x2)]   # cuerpo sin los pies (menos césped)
    if crop.size == 0:
        continue
    crops.append(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)); owners.append(int(r.track_id))
    if len(crops) >= 64:
        flush()
    if i % 5000 == 0 and i:
        print(f"recortes: {100 * i / len(picks):.0f}% · {time.time() - t0:.0f} s", flush=True)
flush()
ids = np.array(sorted(emb_sum))
E = np.stack([emb_sum[t] / emb_n[t] for t in ids]); E /= np.linalg.norm(E, axis=1, keepdims=True)
np.savez_compressed(out / "reid_embed.npz", track_id=ids, emb=E.astype(np.float32), n=np.array([emb_n[t] for t in ids]))
print(f"hecho: {len(ids)} huellas en {time.time() - t0:.0f} s", flush=True)
