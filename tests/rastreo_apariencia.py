"""Seguidor con apariencia (prueba) sobre las detecciones guardadas por tests/barrido_seguimiento.py.

1) rasgos: histograma HSV del torso sin césped de cada detección (como tools/clasificador_equipos.py) -> <clip>_rasgos.npy
2) seguir: movimiento a velocidad constante + IoU con margen (C-BIoU) + parecido de color en un único coste, en dos
   rondas como BYTE (confianza alta, luego baja) y recuperación de pistas perdidas hasta --perdida s si están cerca
   (distancia en alturas de jugador) y se parecen. Examen igual que barrido_seguimiento.examen.

Uso: python tests/rastreo_apariencia.py rasgos 118578
     python tests/rastreo_apariencia.py seguir 118578 [--rejilla lam=0,0.5,1 expand=0.3 perdida=1,3]
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests"))
from barrido_seguimiento import D, examen  # noqa: E402


def hist(im, b) -> np.ndarray:
    import cv2
    x1, y1, x2, y2 = [int(v) for v in b]; h, w = y2 - y1, x2 - x1
    c = im[max(0, y1 + int(.15 * h)):max(0, y1 + int(.55 * h)), max(0, x1 + int(.2 * w)):max(0, x1 + int(.8 * w))]
    if c.size < 12:
        return np.full(128, np.sqrt(1 / 128), np.float32)
    hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)
    m = ~((hsv[..., 0] > 30) & (hsv[..., 0] < 90) & (hsv[..., 1] > 50))
    hh = cv2.calcHist([hsv], [0, 1, 2], m.astype(np.uint8), [8, 4, 4], [0, 180, 0, 256, 0, 256]).ravel()
    s = hh.sum()
    return (np.sqrt(hh / s) if s >= 6 else np.full(128, np.sqrt(1 / 128), np.float32)).astype(np.float32)


def rasgos(clip: str) -> None:
    import cv2
    z = np.load(ROOT / "output" / f"{clip}_det.npz"); d = z["d"]
    cap = cv2.VideoCapture(str(D / "clips" / f"{clip}.mp4")); out = np.zeros((len(d), 128), np.float32)
    idx = defaultdict(list)
    for i, r in enumerate(d):
        idx[int(r[0])].append(i)
    for f in range(int(d[:, 0].max()) + 1):
        ok, im = cap.read()
        if not ok:
            break
        for i in idx.get(f, []):
            out[i] = hist(im, d[i, 1:5])
    np.save(ROOT / "output" / f"{clip}_rasgos.npy", out)


def biou(a, b, e):
    def ex(x):
        c = (x[:, :2] + x[:, 2:]) / 2; wh = (x[:, 2:] - x[:, :2]) * (1 + 2 * e) / 2
        return np.c_[c - wh, c + wh]
    a, b = ex(a), ex(b)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    i = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    ar = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])  # noqa: E731
    return i / (ar(a)[:, None] + ar(b)[None, :] - i + 1e-9)


class Pista:
    __slots__ = ("id", "box", "v", "app", "last", "hits")

    def __init__(self, i, box, app, f):
        self.id, self.box, self.v, self.app, self.last, self.hits = i, box.copy(), np.zeros(4), app.copy(), f, 1

    def pred(self, f):
        return self.box + self.v * (f - self.last)

    def update(self, box, app, f):
        dt = max(1, f - self.last); self.v = 0.6 * self.v + 0.4 * (box - self.box) / dt
        self.box = box.copy(); self.app = 0.9 * self.app + 0.1 * app; self.last = f; self.hits += 1


def seguir(d, A, p, fps, paso):
    from scipy.optimize import linear_sum_assignment
    lam, e = float(p["lam"]), float(p["expand"]); perdida = float(p["perdida"]) * fps
    alta, nueva = float(p.get("alta", 0.4)), float(p.get("nueva", 0.5))
    por_f = defaultdict(list)
    for i, r in enumerate(d):
        por_f[int(r[0])].append(i)
    vivas: list[Pista] = []; nid = 0; F, B, T = [], [], []
    for f in range(0, int(d[:, 0].max()) + 1, paso):
        ii = np.array(por_f.get(f, []), int)
        boxes = d[ii, 1:5] if len(ii) else np.zeros((0, 4)); conf = d[ii, 5] if len(ii) else np.zeros(0)
        apps = A[ii] if len(ii) else np.zeros((0, 128))
        vivas = [t for t in vivas if f - t.last <= perdida]
        libres = list(range(len(vivas))); asign = {}
        for ronda in (conf >= alta, conf < alta):
            dj = np.where(ronda)[0]
            if not len(dj) or not libres:
                continue
            P = np.array([vivas[k].pred(f) for k in libres])
            io = biou(P, boxes[dj], e)
            h = np.maximum(P[:, 3] - P[:, 1], 8)[:, None]
            cp = (P[:, :2] + P[:, 2:]) / 2; cd = (boxes[dj, :2] + boxes[dj, 2:]) / 2
            dist = np.linalg.norm(cp[:, None] - cd[None], axis=2) / h          # en alturas de jugador
            gap = np.array([(f - vivas[k].last) / fps for k in libres])[:, None]
            sim = np.array([vivas[k].app for k in libres]) @ apps[dj].T if lam else np.ones_like(io)
            cost = (1 - io) + lam * (1 - sim)
            # puerta: solapan con margen, o (perdida reciente) cerca y parecida
            ok = (io > 0) | ((dist < 0.6 + 1.2 * gap) & (sim > 0.75) & (gap > 0))
            cost[~ok] = 9
            r, c = linear_sum_assignment(cost)
            for a, b in zip(r, c):
                if cost[a, b] < (1 + lam * 0.4 if ronda[dj[b]] else 0.9 + lam * 0.4):
                    asign[libres[a]] = dj[b]
            libres = [k for k in libres if k not in asign]
        usadas = set(asign.values())
        for k, j in asign.items():
            vivas[k].update(boxes[j], apps[j], f)
        for j in range(len(ii)):
            if j not in usadas and conf[j] >= nueva:
                nid += 1; vivas.append(Pista(nid, boxes[j], apps[j], f))
        sal = [(t.box, t.id) for t in vivas if t.last == f and t.hits >= 3]
        F.append(f); B.append(np.array([s[0] for s in sal]).reshape(-1, 4)); T.append(np.array([s[1] for s in sal]))
    return F, B, T


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("modo", choices=["rasgos", "seguir"]); ap.add_argument("clip")
    ap.add_argument("--rejilla", nargs="*", default=["lam=0,0.5,1,2", "expand=0.3", "perdida=1,3"])
    a = ap.parse_args()
    if a.modo == "rasgos":
        return rasgos(a.clip)
    z = np.load(ROOT / "output" / f"{a.clip}_det.npz"); d = z["d"]; paso = int(z["paso"]); fps = float(z["fps"]) / paso
    A = np.load(ROOT / "output" / f"{a.clip}_rasgos.npy")
    g0 = np.loadtxt(D / f"{a.clip}.txt", delimiter=",", usecols=range(6))
    g = {int(f): np.c_[g0[g0[:, 0] == f][:, 1], g0[g0[:, 0] == f][:, 2:4], g0[g0[:, 0] == f][:, 2:4] + g0[g0[:, 0] == f][:, 4:6]]
         for f in np.unique(g0[:, 0]) if f <= d[:, 0].max()}
    rej = {k: v.split(",") for k, v in (x.split("=") for x in a.rejilla)}
    res = []
    for vals in itertools.product(*rej.values()):
        p = dict(zip(rej, vals)); F, B, T = seguir(d, A, p, fps, paso)
        r = dict(**p, **examen(g, F, B, T)); res.append(r); print(json.dumps(r), flush=True)
    (ROOT / "output" / f"{a.clip}_apariencia.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
