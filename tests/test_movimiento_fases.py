"""Prueba sintética de fases.py: un muñeco de frente que salta y aterriza, y otro de perfil que golpea un balón.

Uso: .venv/bin/python tests/test_movimiento_fases.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analytics.movimiento.metricas import analizar  # noqa: E402

FPS = 60.0
SUELO = 940.0
MUSLO = TIBIA = 220.0


def cuerpo(cad, flex_i, flex_d, valgo=0.0, frente=True, pie_i=None, pie_d=None):
    """Muñeco Halpe26. De frente: piernas separadas en x y valgo como desplazamiento medial de la rodilla.
    De perfil: flexión hacia delante (x+). pie_*: si se da, la posición del tobillo (pie apoyado)."""
    P = np.zeros((26, 2))
    P[19] = cad; P[18] = cad + [0, -250]; P[17] = P[18] + [0, -60]
    P[0:5] = P[17]
    sep = 60 if frente else 4
    for l, (h, c, r, t, dg, dp, ta, codo, mun, sg, flex, pie) in {
            "i": (5, 11, 13, 15, 20, 22, 24, 7, 9, +1, flex_i, pie_i),
            "d": (6, 12, 14, 16, 21, 23, 25, 8, 10, -1, flex_d, pie_d)}.items():
        P[c] = cad + [sg * sep, 0]; P[h] = P[18] + [sg * (80 if frente else 6), 0]
        f = np.radians(flex)
        if frente:
            k = (MUSLO + TIBIA) * np.cos(f / 2)                           # acortamiento aparente al flexionar
            P[t] = P[c] + [0, k] if pie is None else pie
            P[r] = (P[c] + P[t]) / 2 + [-sg * valgo, 0]                   # valgo: rodilla hacia la línea media
            P[ta] = P[t] + [0, 20]; P[dg] = P[t] + [sg * 10, 25]
        else:
            P[r] = P[c] + MUSLO * np.array([np.sin(f / 2), np.cos(f / 2)])
            P[t] = P[r] + TIBIA * np.array([-np.sin(f / 2), np.cos(f / 2)]) if pie is None else pie
            P[ta] = P[t] + [-15, 25]; P[dg] = P[t] + [55, 25]
        P[dp] = P[dg]; P[codo] = P[h] + [0, 120]; P[mun] = P[h] + [0, 230]
    return P


def salto():
    """De pie 0,5 s, contramovimiento, vuelo 0,4 s, aterrizaje con flexión hasta 70° y valgo 40 px, de pie."""
    fr = []
    for t in range(int(2.5 * FPS)):
        s = t / FPS
        if s < 0.5:
            fl, alto = 5, 0
        elif s < 0.8:
            fl, alto = 5 + 40 * np.sin(np.pi * (s - 0.5) / 0.3), 0
        elif s < 1.2:                                                     # vuelo
            fl, alto = 5, 4 * 120 * (s - 0.8) * (1.2 - s) / 0.16
        elif s < 1.5:
            fl, alto = 5 + 65 * np.sin(np.pi / 2 * (s - 1.2) / 0.3), 0
        else:
            fl, alto = 70 - 65 * min(1, (s - 1.5) / 0.6), 0
        k = (MUSLO + TIBIA) * np.cos(np.radians(fl) / 2)
        cad = np.array([500.0, SUELO - k - alto])
        valgo = 40 * np.sin(np.radians(fl)) if s >= 1.2 else 0
        fr.append(cuerpo(cad, fl, fl, valgo=valgo))
    return np.array(fr)


def golpeo():
    """Perfil: pie izquierdo plantado; la pierna derecha arma (rodilla 100°) y golpea con el pie a gran velocidad."""
    fr = []
    pie_i = np.array([520.0, SUELO])
    for t in range(int(2.0 * FPS)):
        s = t / FPS
        cad = np.array([500.0, 500.0])
        if s < 0.6:
            fl_d, ang_muslo = 10, 0.0
        elif s < 1.0:                                                     # armado: muslo atrás, rodilla flexionada
            u = (s - 0.6) / 0.4
            fl_d, ang_muslo = 10 + 90 * u, -30 * u
        elif s < 1.1:                                                     # golpeo: muslo adelante, rodilla se extiende
            u = (s - 1.0) / 0.1
            fl_d, ang_muslo = 100 - 90 * u, -30 + 70 * u
        else:
            u = min(1, (s - 1.1) / 0.4)
            fl_d, ang_muslo = 10, 40 - 40 * u
        P = cuerpo(cad, 15, fl_d, frente=False, pie_i=pie_i)
        m, f = np.radians(ang_muslo), np.radians(fl_d)
        P[14] = P[12] + MUSLO * np.array([np.sin(m), np.cos(m)])
        P[16] = P[14] + TIBIA * np.array([np.sin(m - f), np.cos(m - f)])
        P[25] = P[16] + [-15, 25]; P[21] = P[16] + [55, 25]; P[23] = P[21]
        P[16, 1] = min(P[16, 1], SUELO - 5); P[25, 1] = min(P[25, 1], SUELO - 30); P[21, 1] = min(P[21, 1], SUELO - 30)
        fr.append(P)
    return np.array(fr)


def correr(pts):
    T = len(pts)
    return analizar(pts, np.full((T, 26), 0.9), np.tile([300, 150, 700, 970], (T, 1)).astype(float), FPS)


r = correr(salto())
at = [g for g in r["gestos"] if g["tipo"] == "aterrizaje"]
print("aterrizajes", [(g["contacto_s"], g["flexion_max_s"], round(g["rodilla_max_i"]), round(g["valgo_max_i"] or 0), g["vista"]) for g in at])
assert len(at) == 1, r["gestos"]
g = at[0]
assert abs(g["contacto_s"] - 1.2) < 0.06, g
assert abs(g["flexion_max_s"] - 1.5) < 0.1, g
# De frente la flexión real (70°) NO se ve en 2D: lo que se mide es el valgo. Esperado: rodilla desplazada
# 40·sin(70°) px hacia dentro a media pierna de 180 px → 2·atan(37,6/180) ≈ 23,6°.
assert abs(g["valgo_max_i"] - 23.6) < 3 and abs(g["valgo_max_d"] - 23.6) < 3, g
assert g["diferencia_pies_ms"] < 20, g

r = correr(golpeo())
go = [g for g in r["gestos"] if g["tipo"] == "golpeo"]
print("golpeos", [(g["pierna"], g["armado_s"], g["impacto_s"], round(g["rodilla_armado"]), g["velocidad_pie_hs"]) for g in go])
assert len(go) == 1 and go[0]["pierna"] == "d", r["gestos"]
assert 0.9 <= go[0]["armado_s"] <= 1.05 and 1.0 <= go[0]["impacto_s"] <= 1.12, go[0]
assert abs(go[0]["rodilla_armado"] - 100) < 15, go[0]
print("OK")
