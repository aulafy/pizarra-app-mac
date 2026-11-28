"""Huella de re-identificación de personas de Intel (OpenVINO, person-reidentification-retail-0287, Apache-2.0)
frente al mismo examen que tests/eval_reid_fusion.py (mismas parejas: misma semilla y mismo criterio).

Positivos = las dos mitades de un tramo largo; negativos = compañeros del mismo equipo visibles a la vez. AUC de la
similitud coseno (5 recortes por mitad). Comparar con «SigLIP sola» de eval_reid_fusion.
Uso (entorno con openvino, opencv, numpy, pandas):
  python tests/eval_reid_openvino.py <partido> --xml person-reidentification-retail-0287.xml [--n 150]
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser(); p.add_argument("clip"); p.add_argument("--xml", required=True)
p.add_argument("--n", type=int, default=150); p.add_argument("--save", default=None, help="guardar las huellas por tramo (.npz) para combinarlas en eval_reid_fusion"); a = p.parse_args()
import openvino as ov  # noqa: E402

out = ROOT / "output" / a.clip
d = pd.read_csv(out / "detections.csv", usecols=["frame", "track_id", "cls", "x1", "y1", "x2", "y2", "team_vote"])
d = d[d["cls"] == 2].dropna(subset=["team_vote"]).copy()
cnt = d.groupby("track_id").size()
rng = np.random.default_rng(0)
ids = cnt.index[cnt >= 200].to_numpy()
ids = rng.choice(ids, min(a.n, len(ids)), replace=False)
model = ov.Core().compile_model(a.xml, "CPU")
cap = cv2.VideoCapture(str(ROOT / "uploads" / f"{a.clip}.mp4"))


def emb(rows):
    vs = []
    for r in rows.itertuples():
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(r.frame)); ok, img = cap.read()
        if not ok:
            continue
        x1, y1, x2, y2 = (max(0, int(v)) for v in (r.x1, r.y1, r.x2, r.y2))
        c = img[y1:y2, x1:max(x1 + 4, x2)]
        if c.size < 64:
            continue
        x = cv2.resize(c, (128, 256), interpolation=cv2.INTER_CUBIC).transpose(2, 0, 1)[None].astype(np.float32)  # BGR
        v = model(x)[0][0]
        vs.append(v / (np.linalg.norm(v) + 1e-9))
    if not vs:
        return None
    m = np.mean(vs, 0); return m / np.linalg.norm(m)


half = {}
for tid in ids:
    g = d[d["track_id"] == tid].sort_values("frame")
    h1, h2 = g.iloc[: len(g) // 2], g.iloc[len(g) // 2:]
    e1 = emb(h1.iloc[np.linspace(0, len(h1) - 1, 5).astype(int)]); e2 = emb(h2.iloc[np.linspace(0, len(h2) - 1, 5).astype(int)])
    if e1 is not None and e2 is not None:
        half[tid] = (e1, e2, g["team_vote"].iloc[0], g["frame"].min(), g["frame"].max())
pos = [float(np.dot(v[0], v[1])) for v in half.values()]
neg = []
items = list(half.items())
for i, (ta, va) in enumerate(items):
    for tb, vb in items[i + 1:]:
        if va[2] == vb[2] and va[3] <= vb[4] and vb[3] <= va[4]:
            neg.append(float(np.dot(va[0], vb[0])))
pos, neg = np.array(pos), np.array(neg)
auc = float(np.mean([(x > neg).mean() + 0.5 * (x == neg).mean() for x in pos]))
print(f"positivos {len(pos)} · negativos {len(neg)}")
print(f"Intel re-ID (OpenVINO) sola AUC {auc:.3f}")
if a.save:
    np.savez(a.save, tids=np.array(list(half)), e1=np.stack([v[0] for v in half.values()]), e2=np.stack([v[1] for v in half.values()]))

