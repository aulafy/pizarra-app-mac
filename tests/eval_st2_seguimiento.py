"""Examen del seguimiento en SoccerTrack v2: cambios de identidad frente a las pistas anotadas (22 jugadores).

Detector + seguidor tal como los usa el análisis (analytics.pipeline: detect + new_tracker con ByteTrack), sobre un
tramo seguido de cada clip. En cada fotograma se emparejan jugadores anotados y pistas (húngaro, IoU ≥ 0,5) y se cuenta:
- cambios de identidad: un jugador anotado pasa a otra pista (cuando ya tenía una);
- cobertura: fracción de jugadores-fotograma con pista emparejada;
- pistas por jugador: cuántas pistas distintas recibe cada jugador en el tramo (ideal 1; la fase 2 pide ≤ 3).
Sin compensación de cámara: la panorámica es fija.

Uso: .venv/bin/python tests/eval_st2_seguimiento.py [--clips 118578,132877] [--inicio 0] [--fotogramas 1500] [--json f]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from eval_st2_deteccion import iou  # noqa: E402

D = ROOT / "datasets" / "soccertrack-v2" / "mot"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", default="118578,132877"); ap.add_argument("--inicio", type=int, default=0)
    ap.add_argument("--fotogramas", type=int, default=1500); ap.add_argument("--json")
    a = ap.parse_args()
    from scipy.optimize import linear_sum_assignment
    from analytics.pipeline import GOALKEEPER, PLAYER, Settings, detect, load_models, new_tracker
    s = Settings(); det, _, det_kw, _, backend = load_models(s)
    res = {}
    for c in a.clips.split(","):
        g = np.loadtxt(D / f"{c}.txt", delimiter=",", usecols=range(6))
        cap = cv2.VideoCapture(str(D / "clips" / f"{c}.mp4")); cap.set(cv2.CAP_PROP_POS_FRAMES, a.inicio)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25; tr = new_tracker(int(round(fps)))
        ultima: dict[int, int] = {}; pistas = defaultdict(set); cambios = emp = tot = 0
        for f in range(a.inicio, a.inicio + a.fotogramas):
            ok, im = cap.read()
            if not ok:
                break
            d = detect(det, im, s, det_kw)
            conf = d.confidence if d.confidence is not None else np.ones(len(d))
            d = d[np.isin(d.class_id, [PLAYER, GOALKEEPER]) & (conf >= s.person_conf)]
            d = tr.update_with_detections(d)
            gf = g[g[:, 0] == f]; gid = gf[:, 1].astype(int)
            gb = np.c_[gf[:, 2], gf[:, 3], gf[:, 2] + gf[:, 4], gf[:, 3] + gf[:, 5]]
            tot += len(gb)
            if len(gb) and len(d) and d.tracker_id is not None:
                m = iou(gb, d.xyxy); r, k = linear_sum_assignment(-m)
                for i, j in zip(r, k):
                    if m[i, j] < 0.5:
                        continue
                    t = int(d.tracker_id[j]); p = gid[i]; emp += 1; pistas[p].add(t)
                    if p in ultima and ultima[p] != t:
                        cambios += 1
                    ultima[p] = t
            if (f - a.inicio) % 250 == 0:
                print(f"  {c} f{f}: cambios {cambios}", flush=True)
        n = len(pistas) or 1
        res[c] = dict(fotogramas=f - a.inicio + 1, cambios=cambios, cobertura=round(emp / max(tot, 1), 3),
                      pistas_por_jugador=round(sum(len(v) for v in pistas.values()) / n, 2),
                      peor_jugador=max((len(v) for v in pistas.values()), default=0))
        print(c, res[c], flush=True)
    print(f"{backend}:", json.dumps(res))
    if a.json:
        Path(a.json).write_text(json.dumps(dict(backend=backend, inicio=a.inicio, clips=res), indent=1))


if __name__ == "__main__":
    main()
