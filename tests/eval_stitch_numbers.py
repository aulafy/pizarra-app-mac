"""Examen de la unión de tramos con dorsales leídos: una cadena que junta dos dorsales confirmados distintos es una
unión mal hecha; dos tramos con el mismo dorsal (y equipo) en la misma cadena, una unión bien hecha.

Uso: .venv/bin/python tests/eval_stitch_numbers.py <partido con numbers.json> <copia unida 1> [<copia 2> …]
(las copias: output/<copia>/detections.csv tras stitch.py, con la columna track_id_raw)
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ref = ROOT / "output" / sys.argv[1]
nums = json.loads((ref / "numbers.json").read_text())
cur = pd.read_csv(ref / "detections.csv", usecols=["frame", "track_id", "track_id_raw", "cls"])
cur = cur[cur["cls"] == 2].set_index(["frame", "track_id"])["track_id_raw"]
raw_num = defaultdict(list)                                    # tramo original -> dorsales confirmados (equipo, n)
for w in nums.values():
    if w.get("num") is None or w.get("agree", 0) < 2 or w.get("others", 0) > 0:
        continue
    for f, r in zip(w["fr"], w["reads"]):
        if r == w["num"]:
            raw = cur.get((int(f), int(w["tid"])))
            if raw is not None:
                raw_num[int(raw)].append((w["team"], w["num"]))
truth = {t: max(set(v), key=v.count) for t, v in raw_num.items()}
print(f"tramos originales con dorsal confirmado: {len(truth)}")
for copy in sys.argv[2:]:
    d = pd.read_csv(ROOT / "output" / copy / "detections.csv", usecols=["track_id", "track_id_raw"]).drop_duplicates()
    chain = dict(zip(d["track_id_raw"], d["track_id"]))
    by = defaultdict(list)
    for t, n in truth.items():
        if t in chain:
            by[chain[t]].append(n)
    good = sum(len(v) - len(set(v)) for v in by.values())                      # pares unidos con su mismo dorsal
    bad = sum(len(set(v)) - 1 for v in by.values() if len(set(v)) > 1)          # dorsales distintos mezclados
    print(f"{copy}: uniones correctas {good} · uniones erróneas {bad} · precisión {good / max(1, good + bad):.0%}")
