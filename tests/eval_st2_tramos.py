"""Identidades tras el análisis completo (ByteTrack + stitch.py + …) frente a las pistas de SoccerTrack v2.

Lee output/<salida>/detections.csv (cajas en píxeles del vídeo analizado, con track_id final y track_id_raw de
ByteTrack) y compara con mot/<clip>.txt en los fotogramas analizados. Para cada columna de identidad cuenta:
- cambios: un jugador anotado pasa de una identidad a otra entre fotogramas analizados consecutivos;
- identidades por jugador (ideal 1; la fase 2 pide ≤ 3) y el peor jugador;
- pureza: fracción de las cajas de cada identidad que pertenecen a su jugador mayoritario (uniones equivocadas la bajan);
- cobertura: jugadores-fotograma con caja emparejada (IoU ≥ 0,5).

Uso: .venv/bin/python tests/eval_st2_tramos.py <clip> [--salida st2_<clip>]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from eval_st2_deteccion import iou  # noqa: E402

D = ROOT / "datasets" / "soccertrack-v2" / "mot"


def evaluar(g: np.ndarray, det: pd.DataFrame, col: str, sx: float, sy: float) -> dict:
    from scipy.optimize import linear_sum_assignment
    ultima, ids = {}, defaultdict(set); cambios = emp = tot = 0; dueno = defaultdict(Counter)
    for f, dd in det.groupby("frame"):
        gf = g[g[:, 0] == f]
        if not len(gf):
            continue
        gb = np.c_[gf[:, 2], gf[:, 3], gf[:, 2] + gf[:, 4], gf[:, 3] + gf[:, 5]]
        db = dd[["x1", "y1", "x2", "y2"]].to_numpy() * [sx, sy, sx, sy]
        tot += len(gb)
        m = iou(gb, db); r, c = linear_sum_assignment(-m)
        for i, j in zip(r, c):
            if m[i, j] < 0.5:
                continue
            p = int(gf[i, 1]); t = int(dd[col].iloc[j]); emp += 1; ids[p].add(t); dueno[t][p] += 1
            if p in ultima and ultima[p] != t:
                cambios += 1
            ultima[p] = t
    n = max(len(ids), 1); total_t = sum(sum(v.values()) for v in dueno.values())
    return dict(cambios=cambios, ids_por_jugador=round(sum(len(v) for v in ids.values()) / n, 2),
                peor=max((len(v) for v in ids.values()), default=0),
                pureza=round(sum(max(v.values()) for v in dueno.values()) / max(total_t, 1), 3),
                cobertura=round(emp / max(tot, 1), 3))


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("clip"); ap.add_argument("--salida"); ap.add_argument("--json")
    a = ap.parse_args()
    out = ROOT / "output" / (a.salida or f"st2_{a.clip}")
    det = pd.read_csv(out / "detections.csv"); meta = json.loads((out / "meta.json").read_text())
    import cv2
    cap = cv2.VideoCapture(str(D / "clips" / f"{a.clip}.mp4")); W0, H0 = cap.get(3), cap.get(4)
    sx, sy = W0 / meta.get("width", W0), H0 / meta.get("height", H0)
    det = det[det["cls"] != 0]                                   # sin balón
    g = np.loadtxt(D / f"{a.clip}.txt", delimiter=",", usecols=range(6))
    g = g[g[:, 0] <= det["frame"].max()]
    res = {c: evaluar(g, det, c, sx, sy) for c in ("track_id_raw", "track_id") if c in det}
    for c, r in res.items():
        print(f"{c:13s} {r}")
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
