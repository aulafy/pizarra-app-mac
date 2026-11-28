"""Físico por jugador: donde la calibración resbala no hay velocidad, y ese tiempo no cuenta ni en la distancia ni en
la base de los metros por minuto (si contara, los m/min saldrían más bajos de lo real)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analytics.metrics import player_physical  # noqa: E402

FPS = 25.0
n = 500
x = np.arange(n) * (4.0 / FPS)                  # 4 m/s constantes = 14,4 km/h, 240 m/min
tr = pd.DataFrame(dict(frame=np.arange(n), x=x, y=np.zeros(n), speed_kmh=np.full(n, 14.4), estimated=False))
full = player_physical(tr, FPS)
assert abs(full["m_per_min"] - 240) < 2, full
half = tr.copy()
half.loc[200:399, "speed_kmh"] = np.nan          # 8 s en los que la calibración resbala
h = player_physical(half, FPS)
assert abs(h["m_per_min"] - 240) < 3, h          # el ritmo no cambia
assert h["distance_m"] < 0.65 * full["distance_m"], (h, full)
assert h["seconds_tracked"] == full["seconds_tracked"] and h["seconds_speed"] < 0.65 * full["seconds_speed"]
print("ok físico con tramos sin velocidad", h["m_per_min"], h["seconds_speed"])
