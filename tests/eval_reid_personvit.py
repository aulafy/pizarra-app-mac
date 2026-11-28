"""Huella de PersonViT (re-identificación de personas, Apache-2.0, hustvl/PersonViT portado a Hugging Face por
maennyn/personvit-reid-msmt17-vit-s) con el mismo examen y las mismas parejas que tests/eval_reid_openvino.py.
Su código (modeling_personvit_reid.py) se revisó a mano antes de cargarlo: solo usa torch y transformers.
Uso: .venv/bin/python tests/eval_reid_personvit.py <partido> --model <carpeta local> [--n 150] [--save x.npz]
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser(); p.add_argument("clip"); p.add_argument("--model", required=True)
p.add_argument("--n", type=int, default=150); p.add_argument("--save", default=None); a = p.parse_args()
from transformers import AutoModel  # noqa: E402

out = ROOT / "output" / a.clip
d = pd.read_csv(out / "detections.csv", usecols=["frame", "track_id", "cls", "x1", "y1", "x2", "y2", "team_vote"])
d = d[d["cls"] == 2].dropna(subset=["team_vote"]).copy()
cnt = d.groupby("track_id").size()
rng = np.random.default_rng(0)
ids = cnt.index[cnt >= 200].to_numpy()
ids = rng.choice(ids, min(a.n, len(ids)), replace=False)
dev = "mps" if torch.backends.mps.is_available() else "cpu"
model = AutoModel.from_pretrained(a.model, trust_remote_code=True).to(dev).eval()
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
cap = cv2.VideoCapture(str(ROOT / "uploads" / f"{a.clip}.mp4"))


def emb(rows):
    xs = []
    for r in rows.itertuples():
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(r.frame)); ok, img = cap.read()
        if not ok:
            continue
        x1, y1, x2, y2 = (max(0, int(v)) for v in (r.x1, r.y1, r.x2, r.y2))
        c = img[y1:y2, x1:max(x1 + 4, x2)]
        if c.size < 64:
            continue
        xs.append(cv2.cvtColor(cv2.resize(c, (128, 256), interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB))
    if not xs:
        return None
    x = torch.tensor(np.stack(xs)).permute(0, 3, 1, 2).float() / 255.0
    with torch.no_grad():
        e = model(pixel_values=((x - MEAN) / STD).to(dev), return_dict=True).embeddings.mean(0).cpu().numpy()
    return e / np.linalg.norm(e)


half = {}
for tid in ids:
    g = d[d["track_id"] == tid].sort_values("frame")
    h1, h2 = g.iloc[: len(g) // 2], g.iloc[len(g) // 2:]
    e1 = emb(h1.iloc[np.linspace(0, len(h1) - 1, 5).astype(int)]); e2 = emb(h2.iloc[np.linspace(0, len(h2) - 1, 5).astype(int)])
    if e1 is not None and e2 is not None:
        half[tid] = (e1, e2, g["team_vote"].iloc[0], g["frame"].min(), g["frame"].max())
pos = np.array([float(np.dot(v[0], v[1])) for v in half.values()])
items = list(half.items())
neg = np.array([float(np.dot(va[0], vb[0])) for i, (ta, va) in enumerate(items) for tb, vb in items[i + 1:]
                if va[2] == vb[2] and va[3] <= vb[4] and vb[3] <= va[4]])
auc = float(np.mean([(x > neg).mean() + 0.5 * (x == neg).mean() for x in pos]))
print(f"positivos {len(pos)} · negativos {len(neg)}")
print(f"PersonViT sola AUC {auc:.3f}")
if a.save:
    np.savez(a.save, tids=np.array(list(half)), e1=np.stack([v[0] for v in half.values()]), e2=np.stack([v[1] for v in half.values()]))
