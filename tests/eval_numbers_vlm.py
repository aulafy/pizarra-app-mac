"""Examen de lectores de dorsales: un modelo de visión candidato frente a las lecturas ya hechas por el actual.

Toma recortes que el lector actual (Qwen2.5-VL-7B) ya leyó, recorte a recorte, en un partido (numbers.json, modo
single): la mitad con número leído en una ventana confirmada (varias lecturas iguales) y la otra mitad leídos como
«none». Los recorta igual que tools/read_numbers.py y pregunta lo mismo al candidato. Mide:
  - acuerdo en los números (donde el actual leyó un número confirmado)
  - números inventados (donde el actual dijo «none» y el candidato da un número)
  - segundos por recorte
La referencia no es perfecta (es el modelo actual): los desacuerdos se guardan en una carpeta para mirarlos.
Uso: .venv-vlm/bin/python tests/eval_numbers_vlm.py <partido> <modelo> [--n 60] [--dump carpeta]
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser(); p.add_argument("clip"); p.add_argument("model"); p.add_argument("--n", type=int, default=60)
p.add_argument("--dump", default=None); a = p.parse_args()
TILE = (150, 230)
PROMPT_ONE = ("This is a crop of a football player ({kit}). If a shirt number is clearly readable on the back or "
              "front, answer with only that number. If no number is clearly readable, answer none. Do not guess.")

out = ROOT / "output" / a.clip
nums = json.loads((out / "numbers.json").read_text())
meta = json.loads((out / "meta.json").read_text())
det = pd.read_csv(out / "detections.csv", usecols=["frame", "track_id", "x1", "y1", "x2", "y2"]).set_index(["frame", "track_id"])
pos, neg = [], []
for w in nums.values():
    for f, r in zip(w.get("fr", []), w.get("reads", [])):
        key = (int(f), int(w["tid"]))
        if key not in det.index:
            continue
        if r is not None and w.get("num") == r and w.get("agree", 0) >= 2:
            pos.append((key, r, w.get("team")))
        elif r is None and w.get("num") is None:
            neg.append((key, None, w.get("team")))
rng = np.random.default_rng(0)
pick = lambda L: [L[i] for i in rng.choice(len(L), min(a.n, len(L)), replace=False)]  # noqa: E731
items = pick(pos) + pick(neg)
print(f"recortes: {sum(1 for x in items if x[1] is not None)} con número · {sum(1 for x in items if x[1] is None)} sin número")

cap = cv2.VideoCapture(meta["video_path"])
crops = []
for (f, tid), ref, team in sorted(items, key=lambda x: x[0][0]):
    cap.set(cv2.CAP_PROP_POS_FRAMES, f); ok, img = cap.read()
    if not ok:
        continue
    b = det.loc[(f, tid)]
    b = b.iloc[0] if isinstance(b, pd.DataFrame) else b
    x1, y1, x2, y2 = (int(b[k]) for k in ("x1", "y1", "x2", "y2")); h, w = y2 - y1, x2 - x1
    c = img[max(0, y1 - int(0.1 * h)): y2, max(0, x1 - int(0.25 * w)): x2 + int(0.25 * w)]
    c = cv2.resize(cv2.resize(c, TILE, interpolation=cv2.INTER_CUBIC), None, fx=1.6, fy=1.6, interpolation=cv2.INTER_CUBIC)
    crops.append((c, ref, team, f, tid))

from mlx_vlm import generate, load  # noqa: E402
from mlx_vlm.prompt_utils import apply_chat_template  # noqa: E402
from PIL import Image  # noqa: E402
t0 = time.time(); model, processor = load(a.model); t_load = time.time() - t0
m = next(x for x in json.loads((ROOT / "web" / "data" / "matches.json").read_text()) if x["id"] == a.clip)
kits = {k: f"{(m.get('teams') or {}).get(k, {}).get('kit') or 'team'} kit" for k in ("A", "B")}
agree = wrong = missed = invented = 0; n_pos = n_neg = 0; t1 = time.time()
dump = Path(a.dump) if a.dump else None
if dump:
    dump.mkdir(parents=True, exist_ok=True)
for c, ref, team, f, tid in crops:
    prompt = apply_chat_template(processor, model.config, PROMPT_ONE.format(kit=kits.get(team, "team kit")), num_images=1)
    r = generate(model, processor, prompt, [Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB))], max_tokens=6,
                 temperature=0.0, verbose=False)
    t = (r.text if hasattr(r, "text") else str(r)).strip().lower()
    mm = re.search(r"\b(\d{1,2})\b", t)
    got = int(mm.group(1)) if mm and "none" not in t else None
    if ref is not None:
        n_pos += 1; agree += got == ref; wrong += got is not None and got != ref; missed += got is None
    else:
        n_neg += 1; invented += got is not None
    if dump and got != ref:
        cv2.imwrite(str(dump / f"{f}_{tid}_ref{ref}_got{got}.jpg"), c)
dt = (time.time() - t1) / max(1, len(crops))
print(f"{a.model}: carga {t_load:.0f} s · {dt:.2f} s por recorte")
print(f"  con número ({n_pos}): igual {agree} ({100 * agree / max(1, n_pos):.0f} %) · otro número {wrong} · none {missed}")
print(f"  sin número ({n_neg}): inventa un número {invented} ({100 * invented / max(1, n_neg):.0f} %)")
