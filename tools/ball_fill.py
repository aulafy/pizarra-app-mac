"""Recupera el balón en los huecos: lo busca DONDE DEBERÍA ESTAR, con más resolución.

El detector mira el fotograma entero a 1024 px y un balón lejano mide 5-8 px: se pierde. Entre dos detecciones
separadas ≤ MAX_GAP_S se predice su posición (recta sobre el terreno, contando el giro de la cámara), se recorta una ventana alrededor,
se amplía ×ZOOM y se pasa el detector con umbral bajo. Solo vale un candidato casi en el punto previsto (RADIO): el zoom
confirma por dónde iba el balón; más lejos, casi todo lo que encuentra son botas. Se mira en los fotogramas que se analizaron
sin verlo, no en los de en medio. Nunca se inventa: si no hay candidato,
el hueco sigue siendo hueco. Las filas nuevas se añaden a ball_raw.csv con `src=roi` (copia: ball_raw_prefill.csv).
Uso: .venv/bin/python tools/ball_fill.py <clip> [--no-recompute]
"""
import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analytics import pipeline as PL  # noqa: E402
from analytics.balon_quieto import entre, fondo  # noqa: E402

MAX_GAP_S, WIN, ZOOM, CONF = 1.0, 320, 2.0, 0.08
RADIO = 0.004                                         # del lado mayor de la imagen (8 px en 1920); medido en la ficha A-12

ap = argparse.ArgumentParser(); ap.add_argument("clip"); ap.add_argument("--no-recompute", action="store_true")
ap.add_argument("--stride", type=int, default=1)
ap.add_argument("--no-wasb", action="store_true", help="sin la segunda opinión de WASB")
a = ap.parse_args()
out = ROOT / "output" / a.clip
meta = json.loads((out / "meta.json").read_text())
fps, IW, IH = meta["fps"], meta["width"], meta["height"]
pre = out / "ball_raw_prefill.csv"
if not pre.exists():
    shutil.copy(out / "ball_raw.csv", pre)
raw = pd.read_csv(pre).sort_values("frame")
raw = raw.drop_duplicates("frame", keep="first")
homs = pd.read_csv(out / "homographies.csv").set_index("frame")
hcols = [f"h{i}" for i in range(9)]
hframes = homs.index.to_numpy()

# huecos y posiciones previstas
need = {}
paso = max(a.stride, int(meta.get("frame_stride") or 1))
flow = fondo(dict(meta, camera_flow=str(out / "camera_flow.npz") if (out / "camera_flow.npz").exists() else None))
fr, xs, ys = raw["frame"].to_numpy(), raw["x_px"].to_numpy(), raw["y_px"].to_numpy()
for i in range(len(fr) - 1):
    f0, f1 = int(fr[i]), int(fr[i + 1])
    if 1 < f1 - f0 <= MAX_GAP_S * fps and not any(f0 < c <= f1 for c in meta.get("camera_cuts") or []):   # no entre dos planos
        fs = range(f0 + paso, f1, paso)
        for f, (x, y) in zip(fs, entre(flow, f0, (xs[i], ys[i]), f1, (xs[i + 1], ys[i + 1]), fs)):
            need[f] = (float(x), float(y))
print(f"detecciones {len(fr)} · fotogramas a buscar {len(need)}", flush=True)

det, _, det_kw, _, backend = PL.load_models(PL.Settings())
# segunda opinión (analytics/wasb.py): solo si están sus pesos en models/ (no se distribuyen todavía)
from analytics.wasb import WasbBall  # noqa: E402
wasb = WasbBall() if WasbBall.available() and not a.no_wasb else None
WASB_MIN = 0.3
n_wasb = 0
buf = {}                                                  # fotogramas recientes para WASB (t-2, t-1)
cap = cv2.VideoCapture(str(ROOT / "uploads" / f"{a.clip}.mp4"))
rows, cur, t0 = [], -1, time.time()
_last_pct = -1
for i_need, f in enumerate(sorted(need)):
    pct = int(100 * i_need / max(1, len(need)))
    if pct != _last_pct and pct % 2 == 0:              # progreso para el servidor (serve.py lo lee)
        print(f"balón con zoom: {pct}%", flush=True); _last_pct = pct
    while cur < f:
        if not cap.grab():
            break
        cur += 1
        if wasb is not None and f - 2 <= cur < f:                 # WASB mira los dos anteriores
            ok_, im_ = cap.retrieve()
            if ok_:
                buf[cur] = im_
    ok, img = cap.retrieve()
    if not ok:
        continue
    buf[f] = img
    for k_ in [k_ for k_ in buf if k_ < f - 2]:
        del buf[k_]
    px, py = need[f]
    radius = max(4.0, RADIO * max(IW, IH))

    def second_opinion():
        """El detector no ha encontrado nada válido: WASB en la misma zona con t-2, t-1, t."""
        global n_wasb
        if wasb is None or (f - 1) not in buf or (f - 2) not in buf:
            return
        res = wasb.find([buf[f - 2], buf[f - 1], img], px, py)
        if res is None or res[2] < WASB_MIN or np.hypot(res[0] - px, res[1] - py) > radius:
            return
        j = np.searchsorted(hframes, f); j = min(max(j, 0), len(hframes) - 1)
        H = homs.loc[hframes[j], hcols].to_numpy(float).reshape(3, 3)
        q = H @ np.array([res[0], res[1], 1.0])
        rows.append(dict(frame=f, x_px=float(res[0]), y_px=float(res[1]), x=float(q[0] / q[2]), y=float(q[1] / q[2]),
                         conf=float(res[2]), src="wasb"))
        n_wasb += 1
    x0 = int(np.clip(px - WIN / 2, 0, IW - WIN)); y0 = int(np.clip(py - WIN / 2, 0, IH - WIN))
    crop = cv2.resize(img[y0:y0 + WIN, x0:x0 + WIN], None, fx=ZOOM, fy=ZOOM, interpolation=cv2.INTER_CUBIC)
    r = det(crop, conf=CONF, verbose=False, **det_kw)[0]
    if r.boxes is None or not len(r.boxes):
        second_opinion(); continue
    b = r.boxes.xyxy.cpu().numpy() / ZOOM; c = r.boxes.cls.cpu().numpy().astype(int); s = r.boxes.conf.cpu().numpy()
    keep = c == PL.BALL if hasattr(PL, "BALL") else c == 0
    if not keep.any():
        second_opinion(); continue
    b, s = b[keep], s[keep]
    cx = (b[:, 0] + b[:, 2]) / 2 + x0; cy = (b[:, 1] + b[:, 3]) / 2 + y0
    d = np.hypot(cx - px, cy - py)
    ok_ = d <= radius
    if not ok_.any():
        second_opinion(); continue
    k = int(np.argmax(np.where(ok_, s - d / (4 * radius), -1)))
    j = np.searchsorted(hframes, f); j = min(max(j, 0), len(hframes) - 1)
    H = homs.loc[hframes[j], hcols].to_numpy(float).reshape(3, 3)
    q = H @ np.array([cx[k], cy[k], 1.0]); X, Y = q[0] / q[2], q[1] / q[2]
    rows.append(dict(frame=f, x_px=float(cx[k]), y_px=float(cy[k]), x=float(X), y=float(Y), conf=float(s[k]), src="roi"))
    if len(rows) % 500 == 0:
        print(f"  recuperados {len(rows)} · {time.time() - t0:.0f} s", flush=True)

new = pd.concat([raw.assign(src="det"), pd.DataFrame(rows)], ignore_index=True).sort_values("frame")
new.to_csv(out / "ball_raw.csv", index=False)
print(f"balón: {len(fr)} → {len(new)} fotogramas ({100 * len(new) / meta['frames']:.0f} % del vídeo) · "
      f"recuperados {len(rows)} de {len(need)} buscados (WASB: {n_wasb}) · {time.time() - t0:.0f} s", flush=True)
if not a.no_recompute:
    video = ROOT / "uploads" / f"{a.clip}.mp4"
    subprocess.run([sys.executable, "analyze.py", str(video), "--reuse", "--no-auto-anchor"], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
    m2 = json.loads((out / "meta.json").read_text())
    print("tras recalcular:", {k: m2.get(k) for k in ("ball_measured_pct", "ball_located_pct")})
    subprocess.run([sys.executable, "export_web.py", a.clip, "--video", str(video)], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
