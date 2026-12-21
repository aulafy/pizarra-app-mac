"""Detector de balón WASB (BMVC 2023, MIT, modelo de fútbol entrenado en ISSIA) frente al mismo examen que
tests/eval_ball_model.py (SoccerTrack, balón marcado a mano).

WASB mira 3 fotogramas seguidos (t-2, t-1, t) a 512×288 y da un mapa de calor por fotograma; el balón es el máximo.
La panorámica de SoccerTrack (6500×1000) se parte en mosaicos 16:9 de alto completo (escala parecida a la de ISSIA).
Los pesos se cargan con torch.load(weights_only=True): solo tensores, sin ejecutar código.
Uso: .venv/bin/python tests/eval_ball_wasb.py --repo <WASB-SBDT/src> --weights wasb_soccer_best.pth.tar [--every 24]
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser(); p.add_argument("--repo", type=Path, required=True); p.add_argument("--weights", type=Path, required=True)
p.add_argument("--clip", default="F_20200220_1_0000_0030"); p.add_argument("--every", type=int, default=24)
p.add_argument("--thr", type=float, default=0.5); p.add_argument("--output", type=Path, default=None); p.add_argument("--tile-h", type=int, default=0, help="alto del mosaico (px del vídeo); 0 = alto completo"); a = p.parse_args()
sys.path.insert(0, str(a.repo))
from models.hrnet import HRNet  # noqa: E402

class AD(dict):
    """Diccionario con acceso por atributo (el código de WASB usa OmegaConf: cfg.MODEL.EXTRA…)."""
    def __getattr__(self, k):
        return self[k]


def _ad(x):
    return AD({k: _ad(v) for k, v in x.items()}) if isinstance(x, dict) else [_ad(v) for v in x] if isinstance(x, list) else x


cfg = _ad(yaml.safe_load((a.repo / "configs" / "model" / "wasb.yaml").read_text()))
model = HRNet(cfg)
sd = torch.load(a.weights, map_location="cpu", weights_only=True)
sd = sd.get("model_state_dict", sd.get("state_dict", sd))
sd = {k.replace("module.", ""): v for k, v in sd.items()}
print("pesos:", model.load_state_dict(sd, strict=False))
dev = "mps" if torch.backends.mps.is_available() else "cpu"
model = model.to(dev).eval()
MEAN = np.array([0.485, 0.456, 0.406]); STD = np.array([0.229, 0.224, 0.225])

base = ROOT / "descargas/soccertrack/wide_view"
ann = pd.read_csv(base / "annotations" / f"{a.clip}.csv", header=[0, 1, 2], index_col=0)
ball = next((t, pid) for t, pid in set((c[0], c[1]) for c in ann.columns) if t == "BALL" or pid == "BALL")
cap = cv2.VideoCapture(str(base / "videos" / f"{a.clip}.mp4"))
W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
TH = a.tile_h or H; TW = int(TH * 16 / 9)
starts = [(x, y) for y in np.linspace(0, H - TH, max(1, int(np.ceil(H / (TH * 0.8))))).astype(int)
          for x in np.linspace(0, W - TW, int(np.ceil(W / (TW * 0.8)))).astype(int)]


def read(f):
    cap.set(cv2.CAP_PROP_POS_FRAMES, f); ok, img = cap.read(); return img if ok else None


def prep(tile):
    x = cv2.resize(tile, (512, 288))[:, :, ::-1] / 255.0
    return ((x - MEAN) / STD).transpose(2, 0, 1)


records, t0 = [], time.time()
for f in range(2, len(ann), a.every):
    imgs = [read(f - 2), read(f - 1), read(f)]
    if any(i is None for i in imgs):
        continue
    row = ann.iloc[f]
    l, t, w, h = [row[(ball[0], ball[1], k)] for k in ("bb_left", "bb_top", "bb_width", "bb_height")]
    gt = None if pd.isna(l) else (float(l + w / 2), float(t + h / 2))
    cands = []
    for x0, y0 in starts:
        inp = np.concatenate([prep(im[y0:y0 + TH, x0:x0 + TW]) for im in imgs], axis=0)[None]
        with torch.no_grad():
            out = model(torch.tensor(inp, dtype=torch.float32, device=dev))
        hm = (out[0] if isinstance(out, dict) else out)
        hm = hm[0] if isinstance(hm, (list, tuple)) else hm
        hm = torch.sigmoid(hm[0, -1]).cpu().numpy()                  # mapa del fotograma t
        yy, xx = np.unravel_index(np.argmax(hm), hm.shape)
        cands.append([x0 + (xx + 0.5) * TW / 512, y0 + (yy + 0.5) * TH / 288, float(hm[yy, xx])])
    records.append(dict(frame=f, gt=gt, candidates=cands))
el = time.time() - t0
mx = [max(c[2] for c in r["candidates"]) for r in records]
print(f"máximo del mapa de calor por fotograma: mediana {np.median(mx):.3f} · máx {np.max(mx):.3f}")
for thr in (0.3, 0.5, 0.7):
    ann_n = hits = chosen = correct = wrong = 0
    for r in records:
        if r["gt"] is None:
            continue
        ann_n += 1
        cs = [c for c in r["candidates"] if c[2] >= thr]
        d = [np.hypot(c[0] - r["gt"][0], c[1] - r["gt"][1]) for c in cs]
        hits += bool(d and min(d) <= 15)
        if cs:
            chosen += 1; c = max(cs, key=lambda c: c[2])
            g = np.hypot(c[0] - r["gt"][0], c[1] - r["gt"][1]) <= 15; correct += g; wrong += not g
    print(f"conf>={thr:.2f}: candidato correcto {hits}/{ann_n}, selección correcta {correct}/{ann_n}, incorrecta {wrong}/{chosen}")
print(f"tiempo total {el:.1f}s · {len(records)} fotogramas · {len(starts)} mosaicos por fotograma")
if a.output:
    import json
    a.output.write_text(json.dumps(dict(records=records)))

