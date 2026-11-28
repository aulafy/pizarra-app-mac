"""Formato compacto de los tracks en web/data/<id>.json y su lectura.

Cada track guarda solo x, y (cm) y velocidad (0,1 km/h) por fotograma como enteros de 16 bits en base64 (xq, yq, vq;
-32768 = sin dato). La distancia acumulada (cd), la de alta intensidad (hi) y la velocidad media de 1 s (v1) se
derivan al cargar, igual en la web (common.js: expandTracks) que aquí. En un partido entero los tracks pasaban de
160 MB a una fracción: seis listas de números en texto con 'null' en cada hueco.
"""
from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np

NULL = -32768
SCALE = {"x": 100.0, "y": 100.0, "v": 10.0}


def encode(arr, scale: float) -> str:
    a = np.array([np.nan if v is None else float(v) for v in arr], float)
    q = np.where(np.isfinite(a), np.clip(np.round(a * scale), -32767, 32767), NULL).astype("<i2")
    return base64.b64encode(q.tobytes()).decode("ascii")


def decode(s: str, scale: float) -> list:
    q = np.frombuffer(base64.b64decode(s), "<i2").astype(float)
    return [None if v == NULL else float(v) / scale for v in q]


def pack_track(t: dict) -> dict:
    """En sitio: x, y, v → tramos con dato (seg: [[k0, xq, yq, vq], ...], n = largo total); fuera v1, cd, hi (se
    derivan al leer). Un track unido a lo largo del partido tiene huecos de minutos: solo se guarda donde se le ve."""
    x, y, v = t.pop("x"), t.pop("y"), t.pop("v")
    n = len(x)
    segs, k = [], 0
    while k < n:
        if x[k] is None:
            k += 1; continue
        k0 = k
        while k < n and x[k] is not None:
            k += 1
        segs.append([k0, encode(x[k0:k], SCALE["x"]), encode(y[k0:k], SCALE["y"]), encode(v[k0:k], SCALE["v"])])
    t["n"], t["seg"] = n, segs
    for k_ in ("v1", "cd", "hi"):
        t.pop(k_, None)
    return t


def expand_track(t: dict, fps: float, high_kmh: float) -> dict:
    if "seg" in t:
        n = t.pop("n")
        x, y, v = [None] * n, [None] * n, [None] * n
        for k0, xq, yq, vq in t.pop("seg"):
            for arr, q, k in ((x, xq, "x"), (y, yq, "y"), (v, vq, "v")):
                vals = decode(q, SCALE[k])
                arr[k0:k0 + len(vals)] = vals
        t["x"], t["y"], t["v"] = x, y, v
    elif "xq" in t:
        for k in ("x", "y", "v"):
            t[k] = decode(t.pop(k + "q"), SCALE[k])
    else:
        return t
    x, y, v = t["x"], t["y"], t["v"]
    n = len(x)
    cd, hi, c, h = [0.0] * n, [0.0] * n, 0.0, 0.0
    for k in range(n):
        if k and v[k] is not None and x[k] is not None and x[k - 1] is not None:
            st = float(np.hypot(x[k] - x[k - 1], y[k] - y[k - 1]))
            c += st
            if v[k] >= high_kmh:
                h += st
        cd[k], hi[k] = round(c, 2), round(h, 2)
    w = int(fps)
    vv = np.array([np.nan if a is None else a for a in v], float)
    v1 = [None] * n
    if n >= w:
        ok = np.isfinite(vv).astype(int)
        cs = np.r_[0, np.cumsum(np.nan_to_num(vv))]; co = np.r_[0, np.cumsum(ok)]
        for k in range(n):
            lo = k - w // 2; hi_ = lo + w
            if lo >= 0 and hi_ <= n and co[hi_] - co[lo] == w:
                v1[k] = round(float((cs[hi_] - cs[lo]) / w), 2)
    t["cd"], t["hi"], t["v1"] = cd, hi, v1
    return t


def load(clip: str, root: Path | None = None) -> dict:
    """web/data/<clip>.json con los tracks ya expandidos (x, y, v, v1, cd, hi)."""
    root = root or Path(__file__).resolve().parents[1]
    d = json.loads((root / "web" / "data" / f"{clip}.json").read_text())
    fps = d["meta"]["fps"]; th = (d.get("thresholds") or {}).get("high_intensity_kmh", 19.8)
    for t in d["tracks"]:
        expand_track(t, fps, th)
    return d
