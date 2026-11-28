"""¿Distingue la huella visual (SigLIP) a compañeros con la misma camiseta?

Positivos (mismo jugador): tramos largos partidos en dos mitades; se compara la huella de cada mitad.
Negativos (jugadores distintos): compañeros del mismo equipo visibles a la vez (seguro que son personas distintas).
Mide el AUC (0,5 = azar, 1 = perfecto) de la similitud coseno.
Uso: .venv/bin/python tests/eval_reid.py <clip> [--n 250]
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser(); p.add_argument("clip"); p.add_argument("--n", type=int, default=250); a = p.parse_args()
from transformers import AutoProcessor, SiglipVisionModel  # noqa: E402

out = ROOT / "output" / a.clip
d = pd.read_csv(out / "detections.csv", usecols=["frame", "track_id", "cls", "x1", "y1", "x2", "y2", "team_vote"])
d = d[d["cls"] == 2].dropna(subset=["team_vote"]); d["h"] = d["y2"] - d["y1"]
cnt = d.groupby("track_id").size()
long_ids = cnt.index[cnt >= 200].to_numpy()
rng = np.random.default_rng(0)
long_ids = rng.choice(long_ids, min(a.n, len(long_ids)), replace=False)

dev = "mps" if torch.backends.mps.is_available() else "cpu"
model = SiglipVisionModel.from_pretrained("google/siglip-base-patch16-224").to(dev).eval()
proc = AutoProcessor.from_pretrained("google/siglip-base-patch16-224")
cap = cv2.VideoCapture(str(ROOT / "uploads" / f"{a.clip}.mp4"))


def embed(rows):
    crops = []
    for r in rows.itertuples():
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(r.frame)); ok, img = cap.read()
        if not ok:
            continue
        x1, y1, x2, y2 = (max(0, int(v)) for v in (r.x1, r.y1, r.x2, r.y2))
        c = img[y1:y1 + max(8, int((y2 - y1) * .75)), x1:max(x1 + 4, x2)]
        if c.size:
            crops.append(cv2.cvtColor(c, cv2.COLOR_BGR2RGB))
    if not crops:
        return None
    with torch.no_grad():
        e = torch.nn.functional.normalize(model(**proc(images=crops, return_tensors="pt").to(dev)).pooler_output, dim=1)
    v = e.mean(0).cpu().numpy(); return v / np.linalg.norm(v)


halves = {}
for tid in long_ids:
    g = d[d["track_id"] == tid].sort_values("frame")
    h1, h2 = g.iloc[: len(g) // 2], g.iloc[len(g) // 2:]
    pick = lambda x: x.loc[[x.iloc[i]["h"] and x.index[i] for i in np.linspace(0, len(x) - 1, 3).astype(int)]]  # noqa: E731
    halves[tid] = (embed(h1.iloc[np.linspace(0, len(h1) - 1, 3).astype(int)]), embed(h2.iloc[np.linspace(0, len(h2) - 1, 3).astype(int)]),
                   g["team_vote"].iloc[0], g["frame"].min(), g["frame"].max())
pos = [float(np.dot(v[0], v[1])) for v in halves.values() if v[0] is not None and v[1] is not None]
neg = []
items = list(halves.items())
for i, (ta, va) in enumerate(items):
    for tb, vb in items[i + 1:]:
        if va[2] == vb[2] and va[3] <= vb[4] and vb[3] <= va[4] and va[0] is not None and vb[0] is not None:
            neg.append(float(np.dot(va[0], vb[0])))
pos, neg = np.array(pos), np.array(neg)
auc = float(np.mean([(p_ > neg).mean() + 0.5 * (p_ == neg).mean() for p_ in pos])) if len(neg) else float("nan")
print(f"mismo jugador (n={len(pos)}): similitud mediana {np.median(pos):.3f}")
print(f"compañeros distintos a la vez (n={len(neg)}): similitud mediana {np.median(neg):.3f}")
print(f"AUC = {auc:.3f}  (0,5 = azar · 0,7 = algo útil · 0,9 = muy útil)")
