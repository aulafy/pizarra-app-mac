"""Reglas para dar por bueno un dorsal leído por el modelo de visión (tools/read_numbers.py).

Cada recorte de una ventana de un track se pregunta por separado: un número inventado rara vez se repite en varios
recortes. Validado en un minuto del Manchester City–Liverpool (13 de 19 bien, 1 error, 0 inventados en 44 tracks) y en
el Maspalomas–Las Palmas C (el único «error» era un track que pasaba del 3 al 4 tras un cruce).
"""
from __future__ import annotations

MIN_AGREE = 3          # el mismo número en al menos 3 recortes
def verdict(per: list) -> tuple:
    """(número, acuerdo, lecturas en contra) de las lecturas de una ventana. Se acepta con ≥ 3 iguales y ninguna en
    contra, o ≥ 4 y una sola en contra. Un track que pasa de un jugador a otro dentro de la ventana (cruce: lee 3 y
    luego 4) da lecturas en contra y la ventana se descarta: mejor sin nombre que con el de otro."""
    vals = [v for v in per if v is not None]
    if not vals:
        return None, 0, 0
    best = max(set(vals), key=vals.count)
    agree = vals.count(best); others = len(vals) - agree
    ok = (agree >= MIN_AGREE and others == 0) or (agree >= MIN_AGREE + 1 and others <= 1)
    return (best if ok else None), agree, others


def spread_order(n: int) -> list:
    """Orden de pregunta que cubre la ventana desde el principio (extremos y centro primero): si se para al haber
    acuerdo, el acuerdo abarca la ventana entera y no solo sus primeros fotogramas."""
    if n <= 2:
        return list(range(n))
    order, segs = [0, n - 1], [(0, n - 1)]
    while len(order) < n:
        nxt = []
        for lo, hi in segs:
            if hi - lo > 1:
                mid = (lo + hi) // 2; order.append(mid); nxt += [(lo, mid), (mid, hi)]
        if not nxt:
            break
        segs = nxt
    return order + [i for i in range(n) if i not in order]


def span(per: list, frs: list, num, f0: int, f1: int) -> tuple:
    """Tramo que cubre el número: de la primera a la última lectura que lo dice, hasta el borde de la ventana si no hay
    una lectura en contra en ese lado (si la hay, hasta el punto medio)."""
    yes = [f for v, f in zip(per, frs) if v == num]
    no = [f for v, f in zip(per, frs) if v is not None and v != num]
    lo, hi = min(yes), max(yes)
    before, after = [f for f in no if f < lo], [f for f in no if f > hi]
    s0 = (max(before) + lo) // 2 if before else f0
    s1 = (min(after) + hi) // 2 if after else f1
    return int(s0), int(s1)
