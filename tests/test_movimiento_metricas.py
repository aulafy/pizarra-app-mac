"""Prueba sintética de metricas.py: un muñeco de perfil que corre en el sitio con ángulos y apoyos conocidos.

Uso: .venv/bin/python tests/test_movimiento_metricas.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analytics.movimiento.metricas import analizar  # noqa: E402

FPS, T = 30.0, 120                       # 4 s; zancada de 0,8 s por pierna → 150 pasos/min


def muneco(t):
    """Perfil mirando a la derecha. Rodilla: flexión 20°…80°; pie i apoyado en la 1.ª mitad del ciclo, d en la 2.ª."""
    P = np.zeros((26, 2))
    cad = np.array([500.0, 500.0])
    P[18] = cad + [15, -250]; P[19] = cad; P[17] = P[18] + [0, -60]; P[0] = P[17] + [10, 0]
    for k in (1, 2, 3, 4):
        P[k] = P[0]
    for l, (h, c, r, tb, dg, dp, ta, fase) in {"i": (5, 11, 13, 15, 20, 22, 24, 0.0), "d": (6, 12, 14, 16, 21, 23, 25, 0.5)}.items():
        P[h] = P[18] + [0, 0]; P[c] = cad
        ph = ((t / FPS) / 0.8 + fase) % 1.0
        apoyo = ph < 0.4
        flex = 20.0 if apoyo else 20 + 60 * np.sin(np.pi * (ph - 0.4) / 0.6)
        muslo = np.radians(0.0)
        P[r] = cad + 220 * np.array([np.sin(muslo), np.cos(muslo)])
        ang = muslo - np.radians(flex)                       # tibia hacia atrás
        P[tb] = P[r] + 220 * np.array([np.sin(ang), np.cos(ang)])
        if apoyo:
            P[tb] = [P[tb][0], 940.0]                           # en el suelo, quieto
            P[r] = P[tb] - 220 * np.array([np.sin(ang), np.cos(ang)])
        else:
            P[tb][1] = min(P[tb][1], 940.0) - 40 * np.sin(np.pi * (ph - 0.4) / 0.6)
        P[ta] = P[tb] + [-15, 25]; P[dg] = P[tb] + [55, 25]; P[dp] = P[dg] + [-5, 0]
        P[7 if l == "i" else 8] = P[h] + [0, 120]; P[9 if l == "i" else 10] = P[h] + [20, 230]
    return P


pts = np.array([muneco(t) for t in range(T)])
conf = np.full((T, 26), 0.9)
cajas = np.tile([450, 180, 600, 970], (T, 1)).astype(float)
r = analizar(pts, conf, cajas, FPS)
cad = r["cadencia_ppm"]
print("cadencia", cad, "apoyos", r["apoyos"])
print("contacto ms", [f["contacto_ms"] for f in r["por_pie"]["i"]], "rodilla contacto", [round(f["rodilla_contacto"]) for f in r["por_pie"]["i"]])
assert abs(cad - 150) < 15, cad
for l in "id":
    for f in r["por_pie"][l]:
        assert 230 <= f["contacto_ms"] <= 400, f                # real: 320 ms
        assert abs(f["rodilla_contacto"] - 20) < 8, f
assert max(r["series"]["rodilla_i"]) > 65
print("OK")

# revisión de Codex: ángulo con dos puntos iguales, vista «desconocida» sin truncar, un solo fotograma
from analytics.movimiento import metricas as _M  # noqa: E402
_a = np.array([[0.0, 0.0]]); assert np.isnan(_M.angulo(_a, _a, np.array([[1.0, 0.0]]))[0])
_P = np.full((3, 26, 2), np.nan)
assert list(_M.estimar_vista(_P, 25)) == ["desconocida"] * 3
_P1 = np.random.default_rng(0).uniform(100, 200, (1, 26, 2))
assert len(_M.angulos(_P1, 25)["tronco"]) == 1
print("ok revisión")
