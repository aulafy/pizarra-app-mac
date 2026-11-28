"""Uniones de huecos largos (analytics/reid.py) con y sin huella visual, y hoja de recortes para revisarlas a ojo.

Cada fila de la hoja: último recorte del tramo A | primer recorte del tramo B, con hueco, distancia y similitud.
Uso: .venv/bin/python tests/eval_reid_links.py <clip> [--w-app 1.0] [--n 16] [--sheet salida.jpg]
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analytics import reid as R  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("clip"); p.add_argument("--w-app", type=float, default=1.0); p.add_argument("--n", type=int, default=16)
p.add_argument("--sheet", default=None); p.add_argument("--seed", type=int, default=0)
a = p.parse_args()
out = ROOT / "output" / a.clip
fps = json.load(open(out / "meta.json"))["fps"] if (out / "meta.json").exists() else 25.0
tracks = pd.read_csv(out / "tracks.csv")
n = int(tracks["frame"].max()) + 1
z = np.load(out / "reid_embed.npz")
emb = {int(t): e for t, e in zip(z["track_id"], z["emb"])}

tab = R.chain_table(tracks, fps, n)
print("sin enlazar:", R.concentration(tracks, None, fps))
m0, d0 = R.link(tab, fps)
print("posición+zona:", d0, R.concentration(tracks, m0, fps))
m1, d1 = R.link(tab, fps, emb=emb, w_app=a.w_app)
print(f"posición+zona+huella (w={a.w_app}):", d1, R.concentration(tracks, m1, fps))


def pairs(mapping):
    """Uniones consecutivas dentro de cada cadena: (A, B) con B el siguiente tramo tras A."""
    ch = pd.Series(mapping)
    res = []
    for _, mem in ch.groupby(ch):
        if len(mem) < 2:
            continue
        mem = tab.loc[mem.index].sort_values("start")
        ids = mem.index.to_list()
        res += list(zip(ids[:-1], ids[1:]))
    return res


p0, p1 = set(pairs(m0)), set(pairs(m1))
print(f"uniones: sin huella {len(p0)} · con huella {len(p1)} · comunes {len(p0 & p1)}")
sims = [float(np.dot(emb[x], emb[y])) for x, y in p1 if x in emb and y in emb]
print(f"similitud de las uniones aceptadas con huella: mediana {np.median(sims):.3f}")

if a.sheet:
    det = pd.read_csv(out / "detections.csv", usecols=["frame", "track_id", "x1", "y1", "x2", "y2"])
    rng = np.random.default_rng(a.seed)
    sel = [list(p1)[i] for i in rng.choice(len(p1), min(a.n, len(p1)), replace=False)]
    cap = cv2.VideoCapture(str(ROOT / "uploads" / f"{a.clip}.mp4"))

    def crop(tid, last):
        g = det[det["track_id"] == tid].sort_values("frame")
        g = g.tail(25) if last else g.head(25)                 # el recorte más alto cerca del borde del hueco
        r = g.loc[(g["y2"] - g["y1"]).idxmax()]
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(r["frame"])); ok, img = cap.read()
        x1, y1, x2, y2 = (int(max(0, v)) for v in (r["x1"], r["y1"], r["x2"], r["y2"]))
        pad = int(0.3 * (y2 - y1))
        c = img[max(0, y1 - pad):y2 + pad, max(0, x1 - pad):x2 + pad]
        return cv2.resize(c, (120, int(120 * c.shape[0] / max(1, c.shape[1]))))[:220]

    rows = []
    for x, y in sel:
        ca, cb = crop(x, True), crop(y, False)
        h = 220
        tile = np.full((h + 40, 260, 3), 30, np.uint8)
        tile[:ca.shape[0], :120] = ca; tile[:cb.shape[0], 140:260] = cb
        gap = (tab.loc[y, "start"] - tab.loc[x, "end"]) / fps
        d = np.hypot(tab.loc[y, "x0"] - tab.loc[x, "x1"], tab.loc[y, "y0"] - tab.loc[x, "y1"])
        s = float(np.dot(emb[x], emb[y])) if x in emb and y in emb else float("nan")
        cv2.putText(tile, f"{gap:.0f}s {d:.0f}m sim {s:.2f}", (4, h + 16), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255), 1)
        cv2.putText(tile, f"{x}->{y} {tab.loc[x, 'team']}", (4, h + 34), cv2.FONT_HERSHEY_SIMPLEX, .4, (180, 180, 180), 1)
        rows.append(tile)
    cols = 4
    while len(rows) % cols:
        rows.append(np.zeros_like(rows[0]))
    grid = np.vstack([np.hstack(rows[i:i + cols]) for i in range(0, len(rows), cols)])
    cv2.imwrite(a.sheet, grid)
    print("hoja:", a.sheet)
