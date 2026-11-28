"""Dorsales automáticos con un modelo de visión LOCAL (Ollama), solo donde el dorsal puede leerse.

Por cada tramo de jugador: hasta MAX_CROPS recortes del torso, los más grandes y repartidos en el tiempo (mínimo
MIN_H píxeles de alto). Se pregunta solo "¿qué número lleva?" (o NONE) y se vota: se acepta un número si lo dan
al menos 2 lecturas y el 60 % de las que leen algo. Se para en cuanto 3 lecturas coinciden.
Idea de partida: un pipeline de baloncesto que usa un modelo de visión como "juez" solo en los casos dudosos.

Salida: output/<clip>/jersey.json  {track_id: {number, votes, reads, crops}}
Uso: .venv/bin/python tools/jersey_ocr.py <clip> [--model lfm3-omni:latest] [--min-h 120] [--max-tracks 0]
"""
import argparse
import base64
import json
import re
import time
import urllib.request
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MAX_CROPS = 5
PROMPT = ("This is a football player seen from a distance. What shirt number is printed on the shirt? "
          "Answer with the number only, or NONE if no number is readable.")


def ask(model: str, img: np.ndarray) -> str | None:
    ok, buf = cv2.imencode(".png", img)
    body = json.dumps(dict(model=model, prompt=PROMPT, images=[base64.b64encode(buf).decode()], stream=False,
                           options=dict(temperature=0))).encode()
    req = urllib.request.Request("http://localhost:11434/api/generate", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        txt = json.loads(r.read()).get("response", "").strip()
    m = re.fullmatch(r"\D*(\d{1,2})\D*", txt)
    return m.group(1).lstrip("0") or None if m else None


def crops_for(g: pd.DataFrame, min_h: int) -> list:
    g = g[g["h"] >= min_h].sort_values("frame")
    if g.empty:
        return []
    parts = np.array_split(np.arange(len(g)), min(MAX_CROPS * 2, len(g)))
    cand = [g.iloc[idx].loc[g.iloc[idx]["h"].idxmax()] for idx in parts]
    cand.sort(key=lambda r: -r["h"])
    return cand[:MAX_CROPS]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("clip"); ap.add_argument("--model", default="lfm3-omni:latest")
    ap.add_argument("--min-h", type=int, default=120); ap.add_argument("--max-tracks", type=int, default=0)
    a = ap.parse_args()
    out = ROOT / "output" / a.clip
    d = pd.read_csv(out / "detections.csv", usecols=["frame", "track_id", "cls", "x1", "y1", "x2", "y2"])
    d = d[d["cls"].isin([1, 2])].copy()
    d["h"] = d["y2"] - d["y1"]
    tracks = pd.read_csv(out / "tracks.csv", usecols=["track_id", "team_label", "role"]).drop_duplicates("track_id")
    keep = set(tracks.loc[tracks["team_label"].isin(["A", "B"]), "track_id"])
    tmax = d[d["track_id"].isin(keep)].groupby("track_id")["h"].max()
    ids = tmax.index[tmax >= a.min_h].tolist()
    if a.max_tracks:
        ids = tmax.loc[ids].sort_values(ascending=False).index[:a.max_tracks].tolist()
    jobs = []
    for tid in ids:
        for r in crops_for(d[d["track_id"] == tid], a.min_h):
            jobs.append((int(r["frame"]), int(tid), r))
    jobs.sort()                                          # leer el vídeo en orden
    print(f"{len(ids)} tramos legibles (≥ {a.min_h} px) · {len(jobs)} recortes", flush=True)
    cap = cv2.VideoCapture(str(ROOT / "uploads" / f"{a.clip}.mp4"))
    reads = {tid: [] for tid in ids}
    done, t0, cur, img = set(), time.time(), -1, None
    for i, (f, tid, r) in enumerate(jobs):
        if tid in done:
            continue
        if f != cur:
            cap.set(cv2.CAP_PROP_POS_FRAMES, f); ok, img = cap.read(); cur = f
            if not ok:
                continue
        x1, y1, x2, y2 = (int(max(0, v)) for v in (r["x1"], r["y1"], r["x2"], r["y2"]))
        h = y2 - y1
        crop = img[y1:y1 + int(h * 0.62), max(0, x1 - 4):x2 + 4]   # torso, donde va el dorsal
        if crop.size == 0:
            continue
        crop = cv2.resize(crop, None, fx=max(1.0, 600 / max(1, crop.shape[0])), fy=max(1.0, 600 / max(1, crop.shape[0])),
                          interpolation=cv2.INTER_CUBIC)
        try:
            n = ask(a.model, crop)
        except Exception as e:  # noqa: BLE001
            print("error", e); continue
        reads[tid].append(n)
        got = Counter(x for x in reads[tid] if x)
        if got and got.most_common(1)[0][1] >= 3:
            done.add(tid)
        if i % 50 == 0:
            print(f"{i}/{len(jobs)} · {time.time() - t0:.0f} s", flush=True)
    res = {}
    for tid, rs in reads.items():
        got = Counter(x for x in rs if x)
        if not got:
            continue
        num, v = got.most_common(1)[0]
        if v >= 2 and v >= 0.6 * sum(got.values()):
            res[str(tid)] = dict(number=int(num), votes=v, reads=[x or "-" for x in rs])
    (out / "jersey.json").write_text(json.dumps(res, indent=1))
    print(f"dorsales seguros: {len(res)} de {len(ids)} tramos legibles · {time.time() - t0:.0f} s")
