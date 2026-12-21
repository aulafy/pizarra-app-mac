"""Examen del detector de jugadores en SoccerTrack v2 (10 clips de 4 min, panorámica 4K de partidos universitarios,
los 22 jugadores anotados en cada fotograma; CC BY 4.0, datasets/soccertrack-v2/mot).

Cuenta, con el detector tal como lo usa el análisis (analytics.pipeline.detect: mosaico + fotograma entero):
- recall: jugadores anotados con una caja de jugador/portero a IoU ≥ 0,5 (asignación húngara), por clip y por alto;
- cajas sobrantes: jugador/portero sin pareja (pueden ser suplentes o público; los árbitros no están anotados y se
  cuentan aparte).
Sirve de línea base para el detector que sustituya a Ultralytics (licencia AGPL).

Uso: .venv/bin/python tests/eval_st2_deteccion.py [--cada 100] [--clips 117093,118575] [--json salida.json]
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
D = ROOT / "datasets" / "soccertrack-v2" / "mot"
ALTOS = [(0, 40), (40, 60), (60, 90), (90, 10_000)]


def gt_por_frame(txt: Path) -> dict[int, np.ndarray]:
    a = np.loadtxt(txt, delimiter=",", usecols=range(6))
    out = defaultdict(list)
    for f, _, x, y, w, h in a:
        out[int(f)].append((x, y, x + w, y + h))
    return {k: np.array(v) for k, v in out.items()}


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    ar = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])  # noqa: E731
    return inter / (ar(a)[:, None] + ar(b)[None, :] - inter + 1e-9)


def emparejar(gt: np.ndarray, det: np.ndarray, umbral: float = 0.5) -> np.ndarray:
    """Máscara de GT emparejados (húngaro sobre IoU)."""
    from scipy.optimize import linear_sum_assignment
    ok = np.zeros(len(gt), bool)
    if len(gt) and len(det):
        m = iou(gt, det); r, c = linear_sum_assignment(-m)
        ok[r[m[r, c] >= umbral]] = True
    return ok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cada", type=int, default=100, help="un fotograma de cada N (100 = cada 4 s)")
    ap.add_argument("--clips", default=""); ap.add_argument("--json")
    a = ap.parse_args()
    from analytics.pipeline import GOALKEEPER, PLAYER, REFEREE, Settings, detect, load_models
    s = Settings()
    det, _, det_kw, _, backend = load_models(s)
    clips = a.clips.split(",") if a.clips else sorted(p.stem for p in D.glob("*.txt"))
    res = {}
    tot = defaultdict(lambda: [0, 0]); sobran = arbitros = nfr = 0
    for c in clips:
        gt = gt_por_frame(D / f"{c}.txt"); cap = cv2.VideoCapture(str(D / "clips" / f"{c}.mp4"))
        ok_c = n_c = sob_c = 0
        for f in range(0, max(gt) + 1, a.cada):
            cap.set(cv2.CAP_PROP_POS_FRAMES, f); ok, im = cap.read()
            if not ok or f not in gt:
                continue
            d = detect(det, im, s, det_kw)
            conf = d.confidence if d.confidence is not None else np.ones(len(d))
            pers = d.xyxy[np.isin(d.class_id, [PLAYER, GOALKEEPER]) & (conf >= s.person_conf)]
            arbitros += int(np.sum((d.class_id == REFEREE) & (conf >= s.person_conf)))
            g = gt[f]; m = emparejar(g, pers)
            hs = g[:, 3] - g[:, 1]
            for lo, hi in ALTOS:
                k = (hs >= lo) & (hs < hi); tot[(lo, hi)][0] += int(m[k].sum()); tot[(lo, hi)][1] += int(k.sum())
            ok_c += int(m.sum()); n_c += len(g); sob_c += max(0, len(pers) - int(m.sum())); nfr += 1
        sobran += sob_c
        res[c] = dict(recall=round(ok_c / max(n_c, 1), 3), jugadores=n_c, sobrantes=sob_c)
        print(f"{c}: recall {100 * ok_c / max(n_c, 1):.1f} % ({ok_c}/{n_c}), cajas sobrantes {sob_c}", flush=True)
    r_all = sum(v[0] for v in tot.values()) / max(1, sum(v[1] for v in tot.values()))
    por_alto = {f"{lo}-{hi if hi < 10_000 else ''}px": f"{100 * v[0] / max(v[1], 1):.1f} % de {v[1]}" for (lo, hi), v in tot.items()}
    print(f"TOTAL ({backend}, {nfr} fotogramas): recall {100 * r_all:.1f} %, sobrantes {sobran / max(nfr, 1):.2f}/fotograma, "
          f"árbitros {arbitros / max(nfr, 1):.2f}/fotograma")
    print("  por alto de la caja:", por_alto)
    if a.json:
        Path(a.json).write_text(json.dumps(dict(backend=backend, fotogramas=nfr, recall=round(r_all, 4), por_alto=por_alto,
                                                sobrantes_por_fotograma=round(sobran / max(nfr, 1), 3), clips=res), indent=1))


if __name__ == "__main__":
    main()
