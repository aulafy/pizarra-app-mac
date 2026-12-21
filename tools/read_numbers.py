"""Dorsales leídos con un modelo de visión local (Qwen3-VL-4B en MLX; antes Qwen2.5-VL-7B) → identidad de cada tramo de track.

El OCR del sistema no ve un dorsal suelto como texto; un modelo de visión sí lo lee si se ve (espalda o pecho, a partir
de ~45 px de alto del jugador). Por cada track (con posición o solo recuadro) se cortan ventanas de WIN_S segundos
(un track puede pasar de un jugador a otro tras un cruce), se eligen los recortes más grandes de cada ventana y se
pregunta por el dorsal en una sola imagen (mosaico). Respuesta: número o "none".
Salida: output/<id>/numbers.json {"<track>:<f0>-<f1>": {"num": 9 | null, "raw": "...", "team": "A"}} (caché: no se
vuelve a preguntar lo ya leído).

Uso: .venv-vlm/bin/python tools/read_numbers.py <id> [--from S --to S] [--max N]
"""
from __future__ import annotations

import argparse
import base64
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# Qwen3-VL-4B: mismo acierto que el 7B anterior en el examen (tests/eval_numbers_vlm.py), 2,5 veces más rápido y la
# mitad de descarga (2,9 GB). Se usa el que esté en models/ (el nuevo primero); si no, se descarga de Hugging Face.
MODEL = next((str(ROOT / "models" / n) for n in ("Qwen3-VL-4B-Instruct-4bit", "Qwen2.5-VL-7B-Instruct-4bit")
              if (ROOT / "models" / n).exists()), "mlx-community/Qwen3-VL-4B-Instruct-4bit")
WIN_S = 6.0            # ventana máxima por lectura (un cruce puede cambiar el jugador de un track)
MIN_H = 42             # alto mínimo del recuadro (px de vídeo) para que un dorsal se pueda leer
PER_WIN = 6            # recortes por ventana (mosaico 3 x 2)
SKIP_NEAR_S = 25.0     # una ventana a menos de esto de otra del mismo track con dorsal ya leído no se pregunta
TILE = (150, 230)
PROMPT_CROPS = ("The image is a grid of {n} crops of the SAME football player ({kit}), numbered 1 to {n} from left to "
                "right and top to bottom. For EACH crop, write the shirt number only if its digits are clearly visible "
                "in that crop; otherwise write '-'. Do not guess. Answer with one entry per crop, in the form "
                "'<crop>:<number or ->', separated by commas.")
PROMPT_ONE = ("This is a crop of a football player ({kit}). If a shirt number is clearly readable on the back or "
              "front, answer with only that number. If no number is clearly readable, answer none. Do not guess.")
from analytics.shirtnum import MIN_AGREE, span, spread_order, verdict  # noqa: E402

PROMPT = ("The image shows {n} crops of the SAME football player ({kit}). Read the shirt number printed on the back "
          "or on the front if it is clearly visible in any crop. Answer with only the number (digits). If no number "
          "is clearly readable, answer none.")

p = argparse.ArgumentParser()
p.add_argument("clip"); p.add_argument("--from", dest="t0", type=float, default=0.0)
p.add_argument("--to", dest="t1", type=float, default=None); p.add_argument("--max", type=int, default=None)
p.add_argument("--tids", default=None, help="solo estos ids de ByteTrack (coma), para evaluar")
p.add_argument("--out", default=None, help="archivo de salida (por defecto output/<id>/numbers.json)")
p.add_argument("--budget-min", type=float, default=None, help="tiempo máximo: se leen primero los tracks más largos")
p.add_argument("--min-h", type=int, default=None, help="alto mínimo del recuadro (px)")
p.add_argument("--all-windows", action="store_true", help="leer todas las ventanas aunque el track ya tenga dorsal cerca")
p.add_argument("--model", default=None, help="otro modelo de visión MLX (carpeta o id de Hugging Face), para comparar")
p.add_argument("--mode", choices=["single", "grid"], default="single",
               help="single: cada recorte por separado (pruebas independientes, más lento); grid: mosaico en una pregunta")
a = p.parse_args()

d = json.loads((ROOT / "web" / "data" / f"{a.clip}.json").read_text())
m = next(x for x in json.loads((ROOT / "web" / "data" / "matches.json").read_text()) if x["id"] == a.clip)
meta = d["meta"]; fps = meta["fps"]
kits = {k: f"{(m.get('teams') or {}).get(k, {}).get('name', k)} kit" for k in ("A", "B")}
out_p = Path(a.out) if a.out else ROOT / "output" / a.clip / "numbers.json"
only = {int(x) for x in a.tids.split(",")} if a.tids else None
cache = json.loads(out_p.read_text()) if out_p.exists() else {}
f_lo = int(a.t0 * fps); f_hi = int((a.t1 if a.t1 is not None else meta["seconds"]) * fps)

# recuadros por track (índice ≥ 0) o por track sin campo (índice < 0), con su equipo
occ: dict = defaultdict(list)
for f in range(f_lo, min(f_hi, len(d["boxes"]))):
    for bx in d["boxes"][f]:
        ti = bx[0]
        if ti >= 0:
            t = d["tracks"][ti]
            if t.get("role") == "referee" or t.get("team") not in ("A", "B"):
                continue
            team = t["team"]
        else:
            team = bx[5] if len(bx) > 5 else None
            if team not in ("A", "B", "G"):
                continue
        if bx[4] - bx[2] >= (a.min_h or MIN_H):
            occ[ti].append((f, bx[1:5], team))

# ventanas por track
jobs = []
win = int(WIN_S * fps)
for ti, v in occ.items():
    v.sort(key=lambda o: o[0])
    start = v[0][0]; cur = []
    for o in v + [(10 ** 12, None, None)]:
        if o[0] - start > win or o[1] is None:
            if len(cur) >= 3:
                tid_ = int(d["tracks"][ti]["track_id"]) if ti >= 0 else -ti - 1
                key = f"{tid_}:{cur[0][0]}-{cur[-1][0]}"
                if key not in cache and (only is None or tid_ in only):
                    jobs.append((key, ti, cur))
            start, cur = o[0], []
        if o[1] is not None:
            cur.append(o)
# primero los tracks que más tiempo están a la vista (un nombre confirmado cubre más partido) y, dentro, los recortes
# más grandes; con presupuesto de tiempo, lo que no dé tiempo se queda sin leer
dur = {ti: len(v) for ti, v in occ.items()}
jobs.sort(key=lambda j: (-dur.get(j[1], 0), -max(b[3] - b[1] for _, b, _ in j[2])))
if a.max:
    jobs = jobs[: a.max]
if a.budget_min:                                             # no sacar recortes de lo que no dará tiempo a leer
    jobs = jobs[: int(a.budget_min * 60 / 4.0) + 50]
print(f"ventanas por leer: {len(jobs)} (en caché {len(cache)})", flush=True)
if not jobs:
    sys.exit(0)

from mlx_vlm import generate, load  # noqa: E402
from mlx_vlm.prompt_utils import apply_chat_template  # noqa: E402
from PIL import Image  # noqa: E402

model, processor = load(a.model or MODEL)
config = model.config

need = defaultdict(list)                                     # fotograma → recortes a sacar
for key, ti, cur in jobs:
    picks = sorted(cur, key=lambda o: -(o[1][3] - o[1][1]))[: PER_WIN * 2]
    picks = sorted(picks, key=lambda o: o[0])[:: max(1, len(picks) // PER_WIN)][:PER_WIN]
    for f, b, team in picks:
        need[f].append((key, b))
crops = defaultdict(list)
crop_f = defaultdict(list)                                   # fotograma de cada recorte (para el tramo del número)
_vp = Path(meta["video_path"]) if Path(meta["video_path"]).is_absolute() else ROOT / meta["video_path"]
if not _vp.exists():                                         # en otro Mac (tools/dorsales_cluster.py): copia en web/data
    _vp = ROOT / "web" / "data" / f"{a.clip}.mp4"
cap = cv2.VideoCapture(str(_vp))
for f in sorted(need):
    cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    ok, img = cap.read()
    if not ok:
        continue
    for key, b in need[f]:
        x1, y1, x2, y2 = [int(v) for v in b]; h = y2 - y1; w = x2 - x1
        c = img[max(0, y1 - int(0.1 * h)): y2, max(0, x1 - int(0.25 * w)): x2 + int(0.25 * w)]
        if c.size:                                            # en memoria como JPEG (partido entero: miles de recortes)
            crops[key].append(cv2.imencode(".jpg", cv2.resize(c, TILE, interpolation=cv2.INTER_CUBIC),
                                           [cv2.IMWRITE_JPEG_QUALITY, 92])[1])
            crop_f[key].append(f)

crops = {k: [cv2.imdecode(b_, cv2.IMREAD_COLOR) for b_ in v] for k, v in crops.items()} if len(jobs) < 400 else crops
t_start = time.time()
# un track ya leído no hace falta leerlo en cada ventana: con una lectura cada SKIP_NEAR_S basta (los nombres valen
# seguros entre dos lecturas iguales a menos de 60 s, analytics/official.limit_amateur_names)
confirmed: dict = defaultdict(list)                          # tid → centros (fotograma) de las ventanas con dorsal
for v in cache.values():
    if v.get("num") is not None and "tid" in v:
        confirmed[int(v["tid"])].append((v["f0"] + v["f1"]) / 2)
skipped = 0
for i, (key, ti, cur) in enumerate(jobs):
    if a.budget_min and time.time() - t_start > a.budget_min * 60:
        print(f"presupuesto agotado: {i} de {len(jobs)} ventanas leídas", flush=True)
        break
    tid0 = int(d["tracks"][ti]["track_id"]) if ti >= 0 else -ti - 1
    mid0 = (cur[0][0] + cur[-1][0]) / 2
    if not a.all_windows and any(abs(mid0 - c) < SKIP_NEAR_S * fps for c in confirmed.get(tid0, [])):
        skipped += 1
        continue
    cs = [c_ if isinstance(c_, np.ndarray) and c_.ndim == 3 else cv2.imdecode(c_, cv2.IMREAD_COLOR)
          for c_ in crops.get(key, [])]
    crops[key] = cs
    if not cs:
        continue
    team = cur[0][2]
    kit = kits.get(team, "goalkeeper kit" if team == "G" else "team kit")
    n_c = len(cs)
    tid = int(d["tracks"][ti]["track_id"]) if ti >= 0 else -ti - 1     # id de ByteTrack: estable entre exportaciones
    if a.mode == "single":
        # una pregunta por recorte: lecturas independientes; un número inventado rara vez se repite en dos recortes
        per, frs = [], []
        p1 = apply_chat_template(processor, config, PROMPT_ONE.format(kit=kit), num_images=1)
        order = spread_order(len(cs))
        for j_, o_ in enumerate(order):
            c_ = cs[o_]
            n_, top_, others_ = verdict(per)
            left_ = len(order) - j_
            if n_ is not None or top_ + left_ < MIN_AGREE or others_ > 1:
                break                                      # ya hay acuerdo, o ya no puede haberlo
            big = cv2.resize(c_, None, fx=1.6, fy=1.6, interpolation=cv2.INTER_CUBIC)
            r1 = generate(model, processor, p1, [Image.fromarray(cv2.cvtColor(big, cv2.COLOR_BGR2RGB))],
                          max_tokens=4, temperature=0.0, verbose=False)
            t1 = (r1.text if hasattr(r1, "text") else str(r1)).strip().lower()
            m1 = re.search(r"\b(\d{1,2})\b", t1)
            per.append(int(m1.group(1)) if m1 and "none" not in t1 else None)
            frs.append(int(crop_f[key][o_]) if o_ < len(crop_f[key]) else cur[0][0])
        num, agree, others = verdict(per)
        cache[key] = dict(num=num, agree=agree, others=others, reads=per, fr=frs, team=team, f0=cur[0][0],
                          f1=cur[-1][0], tid=tid)
        if num is not None:
            cache[key]["s0"], cache[key]["s1"] = span(per, frs, num, cur[0][0], cur[-1][0])
            confirmed[tid].append((cur[0][0] + cur[-1][0]) / 2)
        if i % 20 == 0:
            out_p.write_text(json.dumps(cache))
            print(f"{i + 1}/{len(jobs)} · {(time.time() - t_start) / (i + 1):.1f} s por ventana", flush=True)
        continue
    while len(cs) % 3:                                       # mosaico de 3 columnas (huecos en negro)
        cs.append(np.zeros_like(cs[0]))
    mosaic = np.vstack([np.hstack(cs[r:r + 3]) for r in range(0, len(cs), 3)])
    pil = Image.fromarray(cv2.cvtColor(mosaic, cv2.COLOR_BGR2RGB))
    prompt = apply_chat_template(processor, config, PROMPT_CROPS.format(n=n_c, kit=kit), num_images=1)
    res = generate(model, processor, prompt, [pil], max_tokens=8 * n_c, temperature=0.0, verbose=False)
    txt = (res.text if hasattr(res, "text") else str(res)).strip()
    per = [int(x) for i_, x in re.findall(r"(\d+)\s*:\s*(\d{1,2})\b", txt) if 1 <= int(i_) <= n_c]
    cnt = {v: per.count(v) for v in set(per)}
    best = max(cnt, key=cnt.get) if cnt else None
    agree = cnt.get(best, 0) if best is not None else 0
    cache[key] = dict(num=best if agree >= MIN_AGREE and agree > len(per) - agree else None, agree=agree,
                      reads=per, raw=txt[:60], team=team, f0=cur[0][0], f1=cur[-1][0], tid=tid)
    if i % 20 == 0:
        out_p.write_text(json.dumps(cache))
        el = time.time() - t_start
        print(f"{i + 1}/{len(jobs)} · {el / (i + 1):.1f} s por ventana", flush=True)
out_p.write_text(json.dumps(cache))
read = sum(1 for v in cache.values() if v.get("num") is not None)
print(f"hecho: {len(cache)} ventanas, {read} con dorsal leído · {skipped} sin preguntar (track ya leído cerca) · "
      f"{time.time() - t_start:.0f} s")
