"""Motor de opciones de pase (analytics/opciones_pase.py): la física de intercepción y el orden de las opciones."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analytics import opciones_pase as OP  # noqa: E402

libre = OP.p_llega((50, 34), (65, 34), np.array([[50, 60]]))                  # nadie cerca de la línea
cortado = OP.p_llega((50, 34), (65, 34), np.array([[57, 34]]))                # un rival encima de la línea
assert libre > 0.9 and libre - cortado > 0.15, (libre, cortado)   # extremos prudentes: ver CAL_A
# un rival junto al destino pero el receptor está ahí: llega antes el receptor
receptor = OP.p_llega((50, 34), (65, 34), np.array([[67, 34]]), np.array([[65, 34]]))
sin_receptor = OP.p_llega((50, 34), (65, 34), np.array([[67, 34]]))
assert receptor > sin_receptor, (receptor, sin_receptor)
# pase largo por alto: el rival a mitad de camino no lo corta
alto = OP.p_llega((20, 34), (60, 34), np.array([[40, 34]]))
assert alto > 0.8, alto
# el valor de la zona crece hacia la portería rival y hacia el centro
assert OP.valor_zona(95, 34, 105, 68) > OP.valor_zona(70, 34, 105, 68) > OP.valor_zona(30, 34, 105, 68)
assert OP.valor_zona(95, 34, 105, 68) > OP.valor_zona(95, 5, 105, 68)
# opciones: el compañero solo y adelantado va primero; el que tiene un rival delante, después
ops = OP.opciones((50, 34), "P", {"P": (50, 34), "solo": (75, 34), "tapado": (75, 10)},
                  np.array([[62, 22]]), 105, 68)
assert [o["a"] for o in ops][0] == "solo", ops
# resumen: un pase a la mejor opción y otro que deja valor sin usar
filas = [dict(tipo="pass", de="P", a="x", valor_elegida=0.05, mejor=dict(a="x", valor=0.05)),
         dict(tipo="pass", de="P", a="y", valor_elegida=0.01, mejor=dict(a="z", valor=0.04))]
r = OP.resumen(filas)["P"]
assert r["pases"] == 2 and r["mejor"] == 1 and abs(r["perdido"] - 0.03) < 1e-9, r
print("ok")

# casos límite (revisión de Codex): sin posiciones, coordenadas vacías, balón repetido, pasador del otro equipo, fps 0
import pandas as pd
from analytics.profile import from_meta as _fm
_pitch = _fm({})
_ev = pd.DataFrame([dict(type="pass", team="A", from_label="A1", to_label="A2", frame=30, release_s=0.0)])
_tr = pd.DataFrame([dict(frame=0, label="A1", team_label="A", role="player", x=50.0, y=34.0),
                    dict(frame=0, label="A2", team_label="A", role="player", x=65.0, y=34.0),
                    dict(frame=0, label="B1", team_label="B", role="player", x=float("nan"), y=20.0)])
_b = pd.DataFrame([dict(frame=0, x=50.0, y=34.0), dict(frame=0, x=50.0, y=34.0), dict(frame=30, x=65.0, y=34.0)])
_tr["estimated"] = False
assert OP.analizar(_ev, _tr.iloc[0:0], _b, 30, _pitch) == []
assert OP.analizar(_ev, _tr, _b, 0, _pitch) == []
_f = OP.analizar(_ev, _tr, _b, 30, _pitch)
assert len(_f) == 1 and _f[0]["vistos"]["rivales"] == 0 and _f[0]["vistos"]["companeros"] == 1, _f
assert OP.analizar(_ev.assign(team="B"), _tr, _b, 30, _pitch) == []
assert OP.analizar(_ev.assign(frame=float("nan")), _tr, _b, 30, _pitch) == []
print("ok casos límite")

# fantasmas (apagados por defecto): un rival visto hace 1 s y ya fuera de cámara aparece, con menos peso
OP.FANTASMAS = True
_tr2 = pd.concat([_tr.iloc[:2], pd.DataFrame([
    dict(frame=-30, label="B9", team_label="B", role="player", x=57.0, y=34.0, estimated=False),
    dict(frame=-30, label="B2", team_label="B", role="player", x=90.0, y=10.0, estimated=False),
    dict(frame=0, label="B2", team_label="B", role="player", x=90.0, y=10.0, estimated=False)])], ignore_index=True)
_f2 = OP.analizar(_ev, _tr2, _b, 30, _pitch)
assert len(_f2[0]["fantasmas"]) == 1 and 0 < _f2[0]["fantasmas"][0][2] < 1 and _f2[0]["vistos"]["rivales"] == 1, _f2
OP.FANTASMAS = False
print("ok fantasmas")
