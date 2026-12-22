"""Cuánto se equivocan distancia y velocidad con una cámara baja, según el suavizado.

Verdad: trayectorias reales de SkillCorner (datos abiertos, licencia MIT). Se miran con la cámara de un partido amateur real
(c438: 3,6 m de alto) y se les añade el temblor medido en ese partido: blanco + lento (AR de 1 s) + tramos tapados.
  .venv/bin/python research/suavizado/medir.py <tracking.jsonl>
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import savgol_filter

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from analytics import suavizado  # noqa: E402

FPS, CAM, ALTO, FOCAL = 30, np.array([54.5, 76.1]), 3.6, 2235.0


def tramos(ruta, seg=12, tope=400):
    """Trozos de `seg` segundos vistos de verdad (no extrapolados), a 30 por segundo, en campo de 105 x 68."""
    P = {}
    for linea in open(ruta):
        d = json.loads(linea)
        for p in d["player_data"]:
            if p.get("is_detected"):
                P.setdefault(p["player_id"], []).append((d["frame"], p["x"] + 52.5, p["y"] + 34))
    out = []
    for pid, q in sorted(P.items()):
        q = np.array(q)
        for s in np.split(q, np.flatnonzero(np.diff(q[:, 0]) != 1) + 1):
            for a in range(0, len(s) - seg * 10, seg * 10):
                w = s[a:a + seg * 10 + 1]
                t = np.arange(0, seg, 1 / FPS)
                out.append((pid, np.stack([np.interp(t, np.arange(len(w)) / 10, savgol_filter(w[:, c], 11, 2)) for c in (1, 2)], 1)))
    np.random.default_rng(0).shuffle(out)
    return out[:tope]


def observa(T, rg, blanco=.8, lento=2.0, tapado=.04):
    """Lo que vería Pizarra: 1 de cada 2 fotogramas, con el error del punto de apoyo en píxeles llevado al suelo."""
    n = len(T)
    r = T - CAM
    d = np.linalg.norm(r, axis=1)
    e = r / d[:, None]
    lado = np.c_[-e[:, 1], e[:, 0]]
    ar, x = np.zeros(n), rg.normal(0, lento)
    k = np.exp(-1 / FPS / 1.0)
    for i in range(n):
        x = k * x + np.sqrt(1 - k * k) * rg.normal(0, lento)
        ar[i] = x
    v = ar + rg.normal(0, blanco, n)
    for a in np.flatnonzero(rg.random(n) < tapado / 15):       # medio segundo con el recuadro cortado por los pies
        v[a:a + 15] -= rg.uniform(4, 14)
    u = rg.normal(0, 2.0, n)
    mf, ml = d ** 2 / (ALTO * FOCAL), d / FOCAL                  # metros por píxel hacia el fondo y de lado
    O = T - e * (v * mf)[:, None] + lado * (u * ml)[:, None]
    O[1::2] = np.nan
    su, sv = suavizado.PIX
    a, b = (sv * mf) ** 2 + suavizado.SUELO ** 2, (su * ml) ** 2 + suavizado.SUELO ** 2
    cov = np.stack([a * e[:, 0] ** 2 + b * lado[:, 0] ** 2, a * e[:, 1] ** 2 + b * lado[:, 1] ** 2, a * e[:, 0] * e[:, 1] + b * lado[:, 0] * lado[:, 1]], 1)
    return O, cov, e, d


def antes(O):
    i = np.arange(len(O))
    v = np.isfinite(O[:, 0])
    return np.stack([savgol_filter(np.interp(i, i[v], O[v, c]), 31, 2) for c in (0, 1)], 1)


def vel(S):
    return np.gradient(S, axis=0)[12:-12] * FPS


def mide(casos, metodo, **k):
    rg = np.random.default_rng(1)
    F = []
    for _, T in casos:
        O, cov, e, d = observa(T, rg, **k)
        S = antes(O) if metodo is None else suavizado.suaviza(O, cov, FPS, metodo)
        a, b = vel(S), vel(T)
        va, vb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
        F.append((va.sum() / FPS, vb.sum() / FPS, np.abs(va - vb).mean() * 3.6, np.median(np.linalg.norm(S - T, axis=1)), va.max() * 3.6, vb.max() * 3.6,
                  np.abs((a * e[12:-12]).sum(1)).mean(), (va > 5.5).sum() / FPS, (vb > 5.5).sum() / FPS))
    F = np.array(F)
    return dict(distancia=f"{100 * (F[:, 0].sum() / F[:, 1].sum() - 1):+.0f} %", por_tramo=f"{100 * np.median(np.abs(F[:, 0] / F[:, 1] - 1)):.0f} %", vel_kmh=round(F[:, 2].mean(), 2),
                pos_m=round(np.median(F[:, 3]), 2), punta_kmh=round(np.median(np.abs(F[:, 4] - F[:, 5])), 1), hacia_fondo=round(F[:, 6].mean(), 2),
                alta_s=f"{F[:, 7].sum():.0f} de {F[:, 8].sum():.0f}")


if __name__ == "__main__":
    C = tramos(sys.argv[1])
    ids = sorted({p for p, _ in C})
    A, B = [c for c in C if c[0] in ids[::2]], [c for c in C if c[0] in ids[1::2]]
    print(len(A), "tramos para elegir,", len(B), "para comprobar")
    for l in (1., 2., 3., 4.):
        print("temblor lento", l, "px | antes", mide(A, None, lento=l))
        for a in (.5, 1., 1.5, 2., 3.):
            print("   acel", a, mide(A, a, lento=l))
    print("COMPROBACIÓN")
    for l in (1., 2., 3., 4.):
        print(l, "antes  ", mide(B, None, lento=l))
        print(l, "después", mide(B, suavizado.ACEL, lento=l), flush=True)
