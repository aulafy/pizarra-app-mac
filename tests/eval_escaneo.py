"""Compara las predicciones de tools/escaneo.py con las etiquetas puestas a mano en web/etiquetar.html.

- Orientación al recibir: acierto y matriz de confusión (de cara / de lado / de espaldas), sin las «no se ve».
- Escaneos: error medio por recepción y el umbral de giro (en anchos de hombro) que mejor encaja con las etiquetas,
  recalculado con la serie de la nariz guardada (no hace falta volver a pasar el modelo).
Uso: .venv/bin/python tests/eval_escaneo.py <partido> [<partido> …]
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def count_scans(yaw, fps, thr, step=2, min_gap_s=0.5, win_s=0.5):
    ys = [(f, y) for f, y in yaw]
    n, last = 0, -1e9
    for j in range(1, len(ys)):
        back = [y for f, y in ys[max(0, j - int(win_s * fps / step)):j]]
        if back and abs(ys[j][1] - np.median(back)) >= thr and ys[j][0] - last > min_gap_s * fps:
            n += 1; last = ys[j][0]
    return n


pairs_o, pairs_s = [], []
for clip in sys.argv[1:]:
    base = ROOT / "web" / "data" / "escaneo" / clip
    rec = json.loads((base / "recepciones.json").read_text()); lab = json.loads((base / "labels.json").read_text())
    fps = rec["fps"]
    for r in rec["recepciones"]:
        l = lab.get(str(r["id"])) or lab.get(r["id"])
        if not l:
            continue
        if l.get("orientacion") and l["orientacion"] != "no se ve":
            pairs_o.append((r["pred_orientacion"], l["orientacion"]))
        if l.get("cabeza_visible", True) and r["yaw"]:
            pairs_s.append((r["yaw"], int(l.get("escaneos", 0)), fps))
print(f"Orientación: {len(pairs_o)} recepciones etiquetadas")
if pairs_o:
    ok = sum(p == t for p, t in pairs_o)
    print(f"  acierto {ok}/{len(pairs_o)} = {100 * ok / len(pairs_o):.0f} %  (sin predicción: {sum(p is None for p, _ in pairs_o)})")
    for t in ("de cara", "de lado", "de espaldas"):
        c = Counter(p for p, tt in pairs_o if tt == t)
        print(f"  real {t:<12} → predicho {dict(c)}")
print(f"Escaneos: {len(pairs_s)} recepciones con cabeza visible")
if pairs_s:
    best = None
    for thr in np.arange(0.2, 1.01, 0.05):
        err = np.mean([abs(count_scans(y, fps, thr) - t) for y, t, fps in pairs_s])
        if best is None or err < best[1]:
            best = (float(thr), float(err))
    e035 = np.mean([abs(count_scans(y, fps, 0.35) - t) for y, t, fps in pairs_s])
    print(f"  error medio con el umbral actual (0,35): {e035:.2f} escaneos · mejor umbral {best[0]:.2f}: {best[1]:.2f}")
    print(f"  media real {np.mean([t for _, t, _ in pairs_s]):.1f} escaneos en 3 s")
