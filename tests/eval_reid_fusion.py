"""¿Mejora la re-identificación si se combinan señales? Huella visual (SigLIP), color de la ropa y estatura aparente.

Mismo protocolo que tests/eval_reid.py: positivos = las dos mitades de un tramo largo (mismo jugador); negativos =
compañeros del mismo equipo visibles a la vez (personas distintas). Para cada pareja:
  - sig: similitud coseno SigLIP (media de 5 recortes por mitad)
  - col: similitud de histograma de color HSV del torso y de las piernas (camiseta, pantalón, medias)
  - alt: diferencia de estatura aparente: alto del recuadro dividido por el alto esperado a esa altura de la imagen
         (recta alto ~ pie_y ajustada con todos los jugadores del partido), en logaritmo
La combinación es una regresión logística evaluada con validación cruzada por tramos (sin ver los tramos de prueba).
Uso: .venv/bin/python tests/eval_reid_fusion.py <clip> [--n 150]
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser(); p.add_argument("clip"); p.add_argument("--n", type=int, default=150)
p.add_argument("--extra", default=None, help=".npz de eval_reid_openvino --save (huella de Intel), cuarta señal")
a = p.parse_args()
from transformers import AutoProcessor, SiglipVisionModel  # noqa: E402

out = ROOT / "output" / a.clip
d = pd.read_csv(out / "detections.csv", usecols=["frame", "track_id", "cls", "x1", "y1", "x2", "y2", "team_vote"])
d = d[d["cls"] == 2].dropna(subset=["team_vote"]).copy()
d["h"] = d["y2"] - d["y1"]
# alto esperado según la altura del pie en la imagen (perspectiva): recta robusta por tramos de y
fit = np.polyfit(d["y2"], d["h"], 1)
d["r"] = np.log(d["h"] / np.clip(np.polyval(fit, d["y2"]), 5, None))
cnt = d.groupby("track_id").size()
rng = np.random.default_rng(0)
ids = cnt.index[cnt >= 200].to_numpy()
ids = rng.choice(ids, min(a.n, len(ids)), replace=False)

dev = "mps" if torch.backends.mps.is_available() else "cpu"
SIG = ROOT / "models" / "siglip-base-patch16-224"
name = str(SIG) if SIG.exists() else "google/siglip-base-patch16-224"
model = SiglipVisionModel.from_pretrained(name).to(dev).eval()
proc = AutoProcessor.from_pretrained(name)
video = next((p_ for p_ in [ROOT / "uploads" / f"{a.clip}.mp4"] if p_.exists()), None)
cap = cv2.VideoCapture(str(video))


def hist(c):
    hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1], None, [12, 6], [0, 180, 0, 256]).ravel()
    return h / (h.sum() + 1e-9)


def feats(rows):
    crops, hs = [], []
    for r in rows.itertuples():
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(r.frame)); ok, img = cap.read()
        if not ok:
            continue
        x1, y1, x2, y2 = (max(0, int(v)) for v in (r.x1, r.y1, r.x2, r.y2))
        c = img[y1:y2, x1:max(x1 + 4, x2)]
        if c.size < 64:
            continue
        H = c.shape[0]
        crops.append(cv2.cvtColor(c[: max(8, int(H * .75))], cv2.COLOR_BGR2RGB))
        hs.append(np.r_[hist(c[int(H * .2):int(H * .5)]), hist(c[int(H * .5):int(H * .95)])])
    if not crops:
        return None
    with torch.no_grad():
        e = torch.nn.functional.normalize(model(**proc(images=crops, return_tensors="pt").to(dev)).pooler_output, dim=1)
    v = e.mean(0).cpu().numpy()
    return v / np.linalg.norm(v), np.mean(hs, 0), float(rows["r"].median())


half = {}
for tid in ids:
    g = d[d["track_id"] == tid].sort_values("frame")
    h1, h2 = g.iloc[: len(g) // 2], g.iloc[len(g) // 2:]
    f1 = feats(h1.iloc[np.linspace(0, len(h1) - 1, 5).astype(int)])
    f2 = feats(h2.iloc[np.linspace(0, len(h2) - 1, 5).astype(int)])
    if f1 and f2:
        half[tid] = (f1, f2, g["team_vote"].iloc[0], g["frame"].min(), g["frame"].max(), h1["r"].median(), h2["r"].median())


def pair(fa, fb):
    bc = float(np.sum(np.sqrt(fa[1] * fb[1])))                 # Bhattacharyya
    return [float(np.dot(fa[0], fb[0])), bc, abs(fa[2] - fb[2])]


EX = None
if a.extra:
    z = np.load(a.extra); EX = {int(t): (e1, e2) for t, e1, e2 in zip(z["tids"], z["e1"], z["e2"])}
rows = []                                                       # (track a, track b, feats, label)
for t, v in half.items():
    f_ = pair(v[0], v[1])
    if EX is not None:
        if int(t) not in EX:
            continue
        f_ = f_ + [float(np.dot(EX[int(t)][0], EX[int(t)][1]))]
    rows.append((t, t, f_, 1))
items = list(half.items())
for i, (ta, va) in enumerate(items):
    for tb, vb in items[i + 1:]:
        if va[2] == vb[2] and va[3] <= vb[4] and vb[3] <= va[4]:
            f_ = pair(va[0], vb[0])
            if EX is not None:
                if int(ta) not in EX or int(tb) not in EX:
                    continue
                f_ = f_ + [float(np.dot(EX[int(ta)][0], EX[int(tb)][0]))]
            rows.append((ta, tb, f_, 0))
X = np.array([r[2] for r in rows]); y = np.array([r[3] for r in rows])


def auc(s, y):
    pos, neg = s[y == 1], s[y == 0]
    return float(np.mean([(p_ > neg).mean() + 0.5 * (p_ == neg).mean() for p_ in pos]))


print(f"positivos {int(y.sum())} · negativos {int((1 - y).sum())}")
print(f"SigLIP sola            AUC {auc(X[:, 0], y):.3f}")
print(f"color sola             AUC {auc(X[:, 1], y):.3f}")
print(f"estatura sola          AUC {auc(-X[:, 2], y):.3f}")
if X.shape[1] > 3:
    print(f"Intel re-ID sola       AUC {auc(X[:, 3], y):.3f}")
# combinación con validación cruzada por tramos (5 pliegues)
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
tids = np.array(list(half))
fold = {t: i % 5 for i, t in enumerate(rng.permutation(tids))}
score = np.zeros(len(y))
for k in range(5):
    te = np.array([fold[r[0]] == k or fold[r[1]] == k for r in rows])
    tr = np.array([fold[r[0]] != k and fold[r[1]] != k for r in rows])
    sc = StandardScaler().fit(X[tr]); m = LogisticRegression(class_weight="balanced").fit(sc.transform(X[tr]), y[tr])
    score[te] = m.decision_function(sc.transform(X[te]))
print(f"combinación (val. cruzada) AUC {auc(score, y):.3f}")
if X.shape[1] > 3:
    s3 = np.zeros(len(y))
    for k in range(5):
        te = np.array([fold[r[0]] == k or fold[r[1]] == k for r in rows])
        tr = np.array([fold[r[0]] != k and fold[r[1]] != k for r in rows])
        sc_ = StandardScaler().fit(X[tr][:, :3]); m_ = LogisticRegression(class_weight="balanced").fit(sc_.transform(X[tr][:, :3]), y[tr])
        s3[te] = m_.decision_function(sc_.transform(X[te][:, :3]))
    print(f"combinación sin Intel  AUC {auc(s3, y):.3f}")
sc = StandardScaler().fit(X); m = LogisticRegression(class_weight="balanced").fit(sc.transform(X), y)
print("pesos (sig, col, alt):", np.round(m.coef_[0] / sc.scale_, 2).tolist(), "sesgo", round(float(m.intercept_[0] - (m.coef_[0] * sc.mean_ / sc.scale_).sum()), 2))
sys.exit(0)
