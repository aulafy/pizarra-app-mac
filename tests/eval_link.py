"""Examen de unión de tramos: ¿se elige la continuación correcta cuando un jugador desaparece unos segundos?

Se toman tramos largos y se les quita un hueco artificial de G segundos (como si el jugador se tapara): la parte A
acaba, la parte B empieza G s después. Candidatos para continuar A: B y todos los tramos reales del mismo equipo que
empiezan en esa ventana. Se mide qué parte de las veces el mejor candidato es B (acierto top-1) con:
  - posición: distancia entre donde acaba A y donde empieza el candidato (en metros), relativa al tiempo
  - posición + apariencia: lo anterior más la huella (SigLIP + color + estatura, pesos de eval_reid_fusion)
Uso: .venv/bin/python tests/eval_link.py <clip> [--n 80] [--gap 3,8,15]
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser(); p.add_argument("clip"); p.add_argument("--n", type=int, default=80)
p.add_argument("--gap", default="3,8,15"); a = p.parse_args()
from transformers import AutoProcessor, SiglipVisionModel  # noqa: E402

out = ROOT / "output" / a.clip
fps = float(pd.read_json(out / "meta.json", typ="series")["fps"])
tr = pd.read_csv(out / "tracks.csv", usecols=["frame", "x", "y", "estimated", "track_id", "team_label", "role"])
tr = tr[~tr["estimated"].astype(bool) & tr["team_label"].isin(["A", "B"]) & (tr["role"] == "player")]
det = pd.read_csv(out / "detections.csv", usecols=["frame", "track_id", "cls", "x1", "y1", "x2", "y2"])
det = det[det["cls"] == 2].copy(); det["h"] = det["y2"] - det["y1"]
fit = np.polyfit(det["y2"], det["h"], 1)
det["r"] = np.log(det["h"] / np.clip(np.polyval(fit, det["y2"]), 5, None))
dev = "mps" if torch.backends.mps.is_available() else "cpu"
SIG = ROOT / "models" / "siglip-base-patch16-224"
name = str(SIG) if SIG.exists() else "google/siglip-base-patch16-224"
model = SiglipVisionModel.from_pretrained(name).to(dev).eval(); proc = AutoProcessor.from_pretrained(name)
cap = cv2.VideoCapture(str(ROOT / "uploads" / f"{a.clip}.mp4"))
W_SIG, W_COL, W_ALT = 38.0, 6.0, -1.0           # pesos medios de eval_reid_fusion (dos cámaras)


def hist(c):
    hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1], None, [12, 6], [0, 180, 0, 256]).ravel(); return h / (h.sum() + 1e-9)


cache = {}


def feats(tid, f0, f1):
    """Huella del tramo tid entre los fotogramas f0 y f1 (5 recortes)."""
    key = (tid, f0, f1)
    if key in cache:
        return cache[key]
    g = det[(det["track_id"] == tid) & det["frame"].between(f0, f1)].sort_values("frame")
    if len(g) < 3:
        cache[key] = None; return None
    g = g.iloc[np.linspace(0, len(g) - 1, 5).astype(int)]
    crops, hs = [], []
    for r in g.itertuples():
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
        cache[key] = None; return None
    with torch.no_grad():
        e = torch.nn.functional.normalize(model(**proc(images=crops, return_tensors="pt").to(dev)).pooler_output, dim=1)
    v = e.mean(0).cpu().numpy()
    cache[key] = (v / np.linalg.norm(v), np.mean(hs, 0), float(g["r"].median())); return cache[key]


def app_score(fa, fb):
    return W_SIG * float(np.dot(fa[0], fb[0])) + W_COL * float(np.sum(np.sqrt(fa[1] * fb[1]))) + W_ALT * abs(fa[2] - fb[2])


span = tr.groupby("track_id")["frame"].agg(["min", "max", "size"])
team = tr.groupby("track_id")["team_label"].first()
rng = np.random.default_rng(0)
W = int(2 * fps)                                  # 2 s de huella a cada lado
for G in [float(x) for x in a.gap.split(",")]:
    g_f = int(G * fps)
    longs = span[(span["size"] >= 2 * W + g_f + 4 * fps)].index.to_numpy()
    test = rng.choice(longs, min(a.n, len(longs)), replace=False)
    hit_pos = hit_app = hit_col = n = ncand = 0
    for tid in test:
        t = tr[tr["track_id"] == tid].sort_values("frame")
        mid = int(t["frame"].iloc[len(t) // 2])
        a_end, b_start = mid - g_f // 2, mid + g_f - g_f // 2
        A = t[t["frame"] <= a_end]; B = t[t["frame"] >= b_start]
        if len(A) < W or len(B) < W:
            continue
        pe = A[["x", "y"]].iloc[-1].to_numpy(); ta = A["frame"].iloc[-1]
        cands = [("B", B["frame"].iloc[0], B[["x", "y"]].iloc[0].to_numpy(), tid, b_start, b_start + W)]
        lo, hi = ta + 1, ta + g_f + int(3 * fps)
        for c, (f0, f1, _) in span[(span["min"] >= lo) & (span["min"] <= hi)].iterrows():
            if c == tid or team.get(c) != team[tid]:
                continue
            cs = tr[(tr["track_id"] == c) & (tr["frame"] == f0)]
            if cs.empty:
                continue
            cands.append((c, f0, cs[["x", "y"]].iloc[0].to_numpy(), c, f0, f0 + W))
        if len(cands) < 2:
            continue                               # sin rivales no hay examen
        fa = feats(tid, ta - W, ta)
        if fa is None:
            continue
        pos_cost, app_cost, col_cost = [], [], []
        for _, f0, ps, ctid, h0, h1 in cands:
            dt = max(1, f0 - ta) / fps
            pc = max(0.0, np.hypot(*(ps - pe)) - 2.0) / (1.0 + 6.0 * dt)          # metros sobre lo alcanzable
            fb = feats(ctid, h0, h1)
            pos_cost.append(pc)
            app_cost.append(pc - (0.35 * (app_score(fa, fb) - 40.0) if fb is not None else 0.0))
            col_cost.append(pc - (0.35 * W_COL * 3 * (float(np.sum(np.sqrt(fa[1] * fb[1]))) - 0.8) if fb is not None else 0.0))
        n += 1; ncand += len(cands)
        hit_pos += int(np.argmin(pos_cost) == 0); hit_app += int(np.argmin(app_cost) == 0); hit_col += int(np.argmin(col_cost) == 0)
    if n:
        print(f"hueco {G:>4.0f} s · {n} casos · {ncand / n:.1f} candidatos de media · acierto posición "
              f"{100 * hit_pos / n:.0f} % · posición + color {100 * hit_col / n:.0f} % · posición + huella completa {100 * hit_app / n:.0f} %")
