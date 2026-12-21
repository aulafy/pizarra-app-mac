"""Puntúa el events.csv de Pizarra contra anotaciones revisadas externas (formato de elcodabra, issue #1).

Mismo criterio que su score_external.py: mismo tipo dentro de ±1 s (y ±2 s), emparejado voraz uno a uno, equipo ignorado,
intervalo de Wilson al 95 %. Tipos: pass → pass; turnover → possession_change.
Añade: varios clips a la vez (suma), y --buscar-desfase para cuando el vídeo analizado no empieza justo donde el clip anotado.

Uso: .venv/bin/python tests/eval_eventos_externos.py tests/datos/externo_elcodabra/week9-part1.events.json output/<id>/events.csv [más pares…]
     [--desfase 0] [--buscar-desfase 10]
"""
from __future__ import annotations

import argparse
import csv
import json
import math

TIPOS = {"pass": "pass", "turnover": "possession_change"}


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (None, None)
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(c - h, 3), round(c + h, 3))


def verdad(ruta: str) -> list[tuple[str, float]]:
    return [(e["canonical_type"], e["anchor_time_s"]) for e in json.load(open(ruta))["events"]
            if e["canonical_type"] in ("pass", "possession_change")]


def prediccion(ruta: str, desfase: float = 0.0) -> list[tuple[str, float]]:
    return [(TIPOS[r["type"]], float(r["time_s"]) + desfase) for r in csv.DictReader(open(ruta)) if r["type"] in TIPOS]


def aciertos(G, P, tol: float) -> dict:
    pares = sorted((abs(p[1] - g[1]), i, j) for i, p in enumerate(P) for j, g in enumerate(G) if p[0] == g[0] and abs(p[1] - g[1]) <= tol)
    mp, mg = set(), set()
    for _, i, j in pares:
        if i not in mp and j not in mg:
            mp.add(i); mg.add(j)
    return {ty: dict(pred=sum(p[0] == ty for p in P), verdad=sum(g[0] == ty for g in G),
                     tp=sum(1 for i in mp if P[i][0] == ty)) for ty in ("pass", "possession_change")}


def mejor_desfase(G, P, rango: float) -> float:
    pasos = [k / 10 for k in range(int(-rango * 10), int(rango * 10) + 1)]
    return max(pasos, key=lambda d: (sum(v["tp"] for v in aciertos(G, [(t, s + d) for t, s in P], 1.0).values()), -abs(d)))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("pares", nargs="+")
    ap.add_argument("--desfase", type=float, default=0.0); ap.add_argument("--buscar-desfase", type=float, default=0.0)
    a = ap.parse_args()
    assert len(a.pares) % 2 == 0, "pares anotación.json events.csv"
    for tol in (1.0, 2.0):
        tot = {ty: dict(pred=0, verdad=0, tp=0) for ty in ("pass", "possession_change")}
        for k in range(0, len(a.pares), 2):
            G, P = verdad(a.pares[k]), prediccion(a.pares[k + 1], a.desfase)
            d = mejor_desfase(G, P, a.buscar_desfase) if a.buscar_desfase else 0.0
            if d and tol == 1.0:
                print(f"{a.pares[k]}: desfase elegido {d:+.1f} s (ojo: optimista, se elige con estos mismos datos)")
            for ty, v in aciertos(G, [(t, s + d) for t, s in P], tol).items():
                for c in v:
                    tot[ty][c] += v[c]
        for ty, v in tot.items():
            pr = v["tp"] / v["pred"] if v["pred"] else None
            rc = v["tp"] / v["verdad"] if v["verdad"] else None
            print(f"±{tol:.0f} s · {ty:18s} aciertos {v['tp']}/{v['pred']} propuestos · {v['verdad']} reales · "
                  f"precisión {pr if pr is None else round(pr, 2)} {wilson(v['tp'], v['pred'])} · recall {rc if rc is None else round(rc, 2)} (optimista)")


if __name__ == "__main__":
    main()
