"""Calibración estabilizada con el movimiento de cámara: con calibraciones ruidosas por fotograma y el movimiento
exacto de la cámara, el resultado se acerca mucho más a la verdad que cada calibración por separado."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analytics.stabilize import stabilize  # noqa: E402

W, H, FPS, N = 1280, 720, 25.0, 400
rng = np.random.default_rng(0)
img_pts = np.float32([[0.1 * W, 0.35 * H], [0.9 * W, 0.35 * H], [0.1 * W, 0.95 * H], [0.9 * W, 0.95 * H]])
field0 = np.float32([[20, 60], [80, 62], [30, 10], [70, 12]])
H0 = cv2.getPerspectiveTransform(img_pts, field0).astype(float)          # imagen(0) → campo


def A_of(t):                                                              # imagen(0) → imagen(t): giro + algo de zoom
    s = 1 + 0.1 * np.sin(t / 150)
    tx = 300 * np.sin(t / 80); ty = 20 * np.sin(t / 60)
    return np.array([[s, 0, tx + (1 - s) * W / 2], [0, s, ty + (1 - s) * H / 2], [0, 0, 1]])


frames = np.arange(0, N, 2)
Htrue = {int(f): H0 @ np.linalg.inv(A_of(f)) for f in frames}
rows = []
noise = np.zeros((4, 2))
for f in frames:                                                          # ruido correlacionado (como el del modelo)
    noise = 0.7 * noise + 0.3 * rng.normal(0, 1.2, (4, 2))
    P = cv2.perspectiveTransform(img_pts.reshape(-1, 1, 2), Htrue[int(f)]).reshape(4, 2) + noise
    Hn = cv2.getPerspectiveTransform(img_pts, P.astype(np.float32))
    rows.append(dict(frame=int(f), segment=0, **{f"h{i}": v for i, v in enumerate(Hn.flatten())}))
homs = pd.DataFrame(rows)
M = np.array([np.eye(3)] + [A_of(frames[k]) @ np.linalg.inv(A_of(frames[k - 1])) for k in range(1, len(frames))])
flow = dict(frames=frames, M=M, ok=np.r_[False, np.ones(len(frames) - 1, bool)], stride=2)
Hs = stabilize(homs, flow, dict(width=W, height=H, fps=FPS))

grid = np.float32([[x, y] for x in np.linspace(0.1 * W, 0.9 * W, 5) for y in np.linspace(0.4 * H, 0.95 * H, 4)])


def err(Ha, Hb):
    a = cv2.perspectiveTransform(grid.reshape(-1, 1, 2), Ha).reshape(-1, 2)
    b = cv2.perspectiveTransform(grid.reshape(-1, 1, 2), Hb).reshape(-1, 2)
    return float(np.linalg.norm(a - b, axis=1).mean())


raw = {r.frame: np.array([getattr(r, f"h{i}") for i in range(9)]).reshape(3, 3) for r in homs.itertuples()}
inner = [int(f) for f in frames[40:-40]]
e_raw = np.mean([err(raw[f], Htrue[f]) for f in inner])
e_st = np.mean([err(Hs[f], Htrue[f]) for f in inner])
# temblor: cambio de un fotograma al siguiente en un punto fijo del campo (la verdad se mueve con la cámara)
j_raw = np.mean([abs(err(raw[f], raw[f + 2]) - err(Htrue[f], Htrue[f + 2])) for f in inner])
j_st = np.mean([abs(err(Hs[f], Hs[f + 2]) - err(Htrue[f], Htrue[f + 2])) for f in inner])
print(f"error medio: cruda {e_raw:.2f} m · estabilizada {e_st:.2f} m | temblor: {j_raw:.3f} → {j_st:.3f} m")
assert e_st < 0.6 * e_raw, (e_raw, e_st)
assert j_st < 0.3 * j_raw, (j_raw, j_st)
assert all(int(f) in Hs for f in range(int(frames[1]), int(frames[-1])))   # también los fotogramas intermedios
print("ok")

# calibraciones espaciadas (una por segundo, como en análisis antiguos) con movimiento cada 2 fotogramas: la
# calibración estable cubre todo el tramo, no solo los fotogramas calibrados
sparse = homs[homs["frame"] % 24 == 0].reset_index(drop=True)
Hs2 = stabilize(sparse, flow, dict(width=W, height=H, fps=FPS))
assert len(Hs2) >= 0.95 * (int(sparse["frame"].max()) - int(sparse["frame"].min())), len(Hs2)
e_sp = np.mean([err(Hs2[f], Htrue[f]) for f in inner if f in Hs2])
print(f"calibraciones cada 24 fotogramas: {len(Hs2)} fotogramas, error {e_sp:.2f} m")
assert e_sp < 0.6 * e_raw
print("ok espaciadas")

# deriva: con calibraciones coherentes con la cámara, un punto fijo del césped no se mueve; con las crudas (que tiemblan)
# sí, y las que resbalan de golpe se marcan para no contar su velocidad
from analytics.stabilize import DRIFT_KMH, drift, slipping_frames  # noqa: E402
meta = dict(width=W, height=H, fps=FPS)
d_true = np.array(list(drift(Htrue, flow, meta).values()))
d_raw = np.array(list(drift(raw, flow, meta).values()))
d_st = np.array(list(drift({f: Hs[f] for f in Htrue}, flow, meta).values()))
print(f"deriva mediana: verdad {np.median(d_true):.2f} · cruda {np.median(d_raw):.2f} · estabilizada {np.median(d_st):.2f} km/h")
assert np.median(d_true) < 0.01 and np.median(d_st) < 0.3 * np.median(d_raw)
jump = dict(Htrue)
shift = np.array([[1, 0, 3.0], [0, 1, 0], [0, 0, 1]])                    # 3 m de golpe en 6 fotogramas
for f in range(200, 206, 2):
    jump[f] = shift @ Htrue[f]
bad = slipping_frames(drift(jump, flow, meta))
assert {198, 200, 204, 206} <= bad and not (bad & set(range(0, 190))) and not (bad & set(range(216, N))), sorted(bad)
assert DRIFT_KMH == 5.0
print("ok deriva")
