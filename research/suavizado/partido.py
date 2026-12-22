"""Metros por minuto de los jugadores de campo según lo lejos que están de la cámara (no debería depender).
  .venv/bin/python research/suavizado/partido.py <carpeta output del partido> [--antes]"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from analytics import metrics  # noqa: E402

warnings.filterwarnings("ignore")
o = Path(sys.argv[1])
m = json.loads((o / "meta.json").read_text())
m["camera_flow"], m["video_path"] = str(o / "camera_flow.npz"), None
if "--antes" in sys.argv:
    metrics.anota = lambda d, *a, **k: d
r = metrics.compute(pd.read_csv(o / "detections.csv"), pd.read_csv(o / "ball_raw.csv"), pd.read_csv(o / "homographies.csv"), m)
t = r["tracks"]
t = t[(t.role == "player") & t.speed_kmh.notna()]
C = np.array(m["calibration"]["camera"][:2])
t = t.assign(d=pd.cut(np.hypot(t.x - C[0], t.y - C[1]), [0, 20, 30, 40, 50, 60, 80, 120]))
print(t.groupby("d", observed=True).speed_kmh.agg(n="size", mediana="median", p95=lambda x: x.quantile(.95), m_min=lambda x: x.mean() * 1000 / 60).round(1))
p = r["players"]
q = p[p.role == "player"].groupby("team")[["distance_m", "seconds_speed", "high_intensity_m", "sprints"]].sum()
print(q.assign(m_min=q.distance_m / q.seconds_speed * 60).round(1), "\nposesión asignada", m["possession_assigned_pct"], "\neventos", r["events"].type.value_counts().to_dict() if "events" in r else "", flush=True)
