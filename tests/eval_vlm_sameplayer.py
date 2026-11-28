"""¿Sabe un modelo de visión (Qwen3-VL) si dos recortes son el mismo jugador? (para las correcciones de 1 minuto)

Mismo protocolo que tests/eval_reid.py: positivos = principio y final de un tramo largo (mismo jugador, segundos
distintos); negativos = compañeros del mismo equipo visibles a la vez (personas distintas). Se ponen los dos recortes
lado a lado y se pregunta si son la misma persona. Mide acierto en positivos y negativos y segundos por pareja.
Uso: .venv-vlm/bin/python tests/eval_vlm_sameplayer.py <partido> [--model …] [--n 30]
"""
import argparse
import re
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser(); p.add_argument("clip"); p.add_argument("--model", default="mlx-community/Qwen3-VL-4B-Instruct-4bit")
p.add_argument("--n", type=int, default=30); p.add_argument("--score", action="store_true"); a = p.parse_args()
PROMPT = ("The image shows two crops of football players from the SAME team, side by side (left and right), taken a few "
          "seconds apart. Are they the SAME person? Compare hair, skin, build, height, shoes, socks and any visible "
          "number. Answer only yes or no.")
PROMPT_SCORE = ("The image shows two crops of football players from the SAME team, side by side (left and right), taken a "
                "few seconds apart. How likely is it that they are the SAME person? Compare hair, skin, build, height, "
                "shoes, socks and any visible number. Answer with a single integer from 0 (surely different) to 10 "
                "(surely the same).")

out = ROOT / "output" / a.clip
d = pd.read_csv(out / "detections.csv", usecols=["frame", "track_id", "cls", "x1", "y1", "x2", "y2", "team_vote"])
d = d[(d["cls"] == 2)].dropna(subset=["team_vote"])
d = d[(d["y2"] - d["y1"]) >= 45]                                 # recortes con algo de detalle
cnt = d.groupby("track_id").size()
rng = np.random.default_rng(1)
longs = cnt.index[cnt >= 150].to_numpy()
pos, neg = [], []
for tid in rng.permutation(longs):
    g = d[d["track_id"] == tid].sort_values("frame")
    if g["frame"].iloc[-1] - g["frame"].iloc[0] < 100:
        continue
    pos.append((g.iloc[5], g.iloc[-5]))
    if len(pos) >= a.n:
        break
by_f = d.groupby("frame")
for f in rng.permutation(d["frame"].unique()):
    g = by_f.get_group(f)
    for team, gg in g.groupby("team_vote"):
        if len(gg) >= 2:
            r = gg.sample(2, random_state=int(f) % 1000)
            neg.append((r.iloc[0], r.iloc[1]))
            break
    if len(neg) >= a.n:
        break
print(f"parejas: {len(pos)} mismo jugador · {len(neg)} compañeros distintos")

meta = pd.read_json(out / "meta.json", typ="series")
cap = cv2.VideoCapture(str(meta["video_path"]))


def crop(r):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(r.frame)); ok, img = cap.read()
    x1, y1, x2, y2 = (int(v) for v in (r.x1, r.y1, r.x2, r.y2)); h, w = y2 - y1, x2 - x1
    c = img[max(0, y1 - int(.08 * h)): y2 + int(.04 * h), max(0, x1 - int(.2 * w)): x2 + int(.2 * w)]
    return cv2.resize(c, (180, 300), interpolation=cv2.INTER_CUBIC)


from mlx_vlm import generate, load  # noqa: E402
from mlx_vlm.prompt_utils import apply_chat_template  # noqa: E402
from PIL import Image  # noqa: E402
model, processor = load(a.model)
prompt = apply_chat_template(processor, model.config, PROMPT_SCORE if a.score else PROMPT, num_images=1)
res = {"pos": [], "neg": []}; t0 = time.time()
for kind, pairs in (("pos", pos), ("neg", neg)):
    for r1, r2 in pairs:
        im = np.hstack([crop(r1), np.full((300, 12, 3), 255, np.uint8), crop(r2)])
        o = generate(model, processor, prompt, [Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))], max_tokens=3,
                     temperature=0.0, verbose=False)
        t = (o.text if hasattr(o, "text") else str(o)).strip().lower()
        if a.score:
            m_ = re.search(r"\d+", t); res[kind].append(int(m_.group()) if m_ else None); continue
        res[kind].append(1 if re.match(r"\s*yes", t) else 0 if re.match(r"\s*no", t) else None)
n = len(pos) + len(neg)
if a.score:
    P = np.array([x for x in res["pos"] if x is not None]); N = np.array([x for x in res["neg"] if x is not None])
    auc = float(np.mean([(x > N).mean() + 0.5 * (x == N).mean() for x in P])) if len(P) and len(N) else float("nan")
    print(f"{a.model}: {(time.time() - t0) / max(1, n):.2f} s por pareja · nota mediana mismo {np.median(P):.0f} / distintos {np.median(N):.0f} · AUC {auc:.3f}")
    raise SystemExit
yes_pos = sum(1 for x in res["pos"] if x == 1); no_neg = sum(1 for x in res["neg"] if x == 0)
print(f"{a.model}: {(time.time() - t0) / max(1, n):.2f} s por pareja")
print(f"  mismo jugador → «sí»: {yes_pos}/{len(pos)} · compañeros distintos → «no»: {no_neg}/{len(neg)}")
print(f"  acierto global {100 * (yes_pos + no_neg) / max(1, n):.0f} % (50 % = azar)")
