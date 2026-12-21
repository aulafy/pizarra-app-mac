"""SoccerTrack v2 (MOT, 22 jugadores por fotograma) -> teselas COCO para entrenar un detector de personas con licencia
abierta (RF-DETR, Apache 2.0) que sustituya al de Ultralytics (AGPL).

Teselas de 704 px a resolución nativa (los jugadores miden 20-80 px en la panorámica 4K) con 20 % de solape; una
tesela sin jugadores de cada 4 se guarda (para aprender a no ver al público). Clips de prueba fuera del entreno:
118578 y 132877 (los «Test Videos» del reto).

Uso: .venv/bin/python tools/st2_a_coco.py --dst datasets/st2_coco [--cada 50]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "datasets" / "soccertrack-v2" / "mot"
PRUEBA = {"118578", "132877"}
T = 704


def offs(n: int) -> list[int]:
    last = max(0, n - T); step = int(T * 0.8)
    return list(range(0, last, step)) + [last]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dst", default=str(ROOT / "datasets" / "st2_coco")); ap.add_argument("--cada", type=int, default=50)
    ap.add_argument("--valid", default="128058", help="clip para validación durante el entreno")
    a = ap.parse_args()
    dst = Path(a.dst); rng = np.random.default_rng(0)
    splits = {k: dict(images=[], annotations=[], categories=[dict(id=0, name="persona", supercategory="persona")])
              for k in ("train", "valid", "test")}
    for txt in sorted(D.glob("*.txt")):
        c = txt.stem; sp = "test" if c in PRUEBA else "valid" if c == a.valid else "train"
        g = np.loadtxt(txt, delimiter=",", usecols=range(6))
        cap = cv2.VideoCapture(str(D / "clips" / f"{c}.mp4")); out = dst / sp; out.mkdir(parents=True, exist_ok=True)
        for f in range(0, int(g[:, 0].max()) + 1, a.cada):
            cap.set(cv2.CAP_PROP_POS_FRAMES, f); ok, im = cap.read()
            if not ok:
                continue
            b = g[g[:, 0] == f][:, 2:6]                                     # x, y, w, h
            H, W = im.shape[:2]
            for y0 in offs(H):
                for x0 in offs(W):
                    cx, cy = b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2
                    k = (cx >= x0) & (cx < x0 + T) & (cy >= y0) & (cy < y0 + T)
                    if not k.any() and rng.random() > 0.25:
                        continue
                    S = splits[sp]; iid = len(S["images"]); name = f"{c}_{f:05d}_{x0}_{y0}.jpg"
                    cv2.imwrite(str(out / name), im[y0:y0 + T, x0:x0 + T], [cv2.IMWRITE_JPEG_QUALITY, 92])
                    tile = im[y0:y0 + T, x0:x0 + T]
                    S["images"].append(dict(id=iid, file_name=name, width=tile.shape[1], height=tile.shape[0]))
                    for x, y, w, h in b[k]:
                        x1, y1 = max(0.0, x - x0), max(0.0, y - y0)
                        x2, y2 = min(tile.shape[1], x + w - x0), min(tile.shape[0], y + h - y0)
                        if x2 - x1 > 2 and y2 - y1 > 2:
                            S["annotations"].append(dict(id=len(S["annotations"]), image_id=iid, category_id=0,
                                                         bbox=[round(x1, 1), round(y1, 1), round(x2 - x1, 1), round(y2 - y1, 1)],
                                                         area=round((x2 - x1) * (y2 - y1), 1), iscrowd=0))
        print(c, sp, flush=True)
    for sp, S in splits.items():
        (dst / sp / "_annotations.coco.json").write_text(json.dumps(S))
        print(sp, len(S["images"]), "teselas,", len(S["annotations"]), "cajas")


if __name__ == "__main__":
    main()
