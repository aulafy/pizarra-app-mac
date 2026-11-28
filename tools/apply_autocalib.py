"""Aplica la calibración automática (PnLCalib en fotogramas clave) a un partido ya analizado y lo deja listo en la web.

1. Filtra las calibraciones (analytics/autocalib.py) y escribe output/<clip>/homographies.csv.
2. Deduce el movimiento de la cámara entre fotogramas a partir de las homografías suavizadas (camera.npz),
   que es lo que necesita la unión de tramos de seguimiento.
3. Une tramos (stitch.py), recalcula métricas y momentos (analyze.py --reuse) y exporta a la web.

Uso: .venv/bin/python tools/apply_autocalib.py <clip> --keyframes output/<clip>_pnl.npz
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analytics import autocalib  # noqa: E402
from analytics.metrics import smooth_homographies  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("clip")
p.add_argument("--keyframes", required=True)
p.add_argument("--no-stitch", action="store_true")
a = p.parse_args()

out = ROOT / "output" / a.clip
video = ROOT / "uploads" / f"{a.clip}.mp4"
meta = json.loads((out / "meta.json").read_text())
fps, n = meta["fps"], meta["frames"]

z = np.load(a.keyframes)
size = (int(meta.get("width", 1920)), int(meta.get("height", 1080)))
k = autocalib.filter_keyframes(z["frames"], z["H"], z["err"], z["pos"], fps, size=size)
print(f"Calibraciones: {k['kept']} de {k['total']} válidas (error alto {k['rejected_err']}, posición absurda "
      f"{k['rejected_pos']}, incoherentes {k['rejected_incoherent']}) · cámara en {np.round(k['camera'], 1)}")
homs = autocalib.to_homographies(k["frames"], k["H"], fps)
gaps = homs.groupby("segment").frame.agg(["min", "max"])
cover = float(((gaps["max"] - gaps["min"]) + 1).sum() / n)
print(f"Segmentos: {len(gaps)} · cobertura del vídeo: {cover:.1%}")

hp = out / "homographies.csv"
if hp.exists() and not (out / "homographies_keypoints.csv").exists():
    shutil.copy(hp, out / "homographies_keypoints.csv")
homs.to_csv(hp, index=False)
meta.pop("fixed_camera", None)
meta["calibration"] = dict(method="pnlcalib_keyframes", kept=k["kept"], total=k["total"], coverage=round(cover, 3),
                           segments=int(len(gaps)), camera=k["camera"], every_frames=int(np.median(np.diff(z["frames"]))))
meta["homography_coverage"] = round(cover, 3)
(out / "meta.json").write_text(json.dumps(meta, indent=2, default=float))

# Movimiento de cámara: píxeles del fotograma f-1 -> f = inv(H_f) · H_{f-1} (H: imagen -> campo, suavizadas)
Hs = smooth_homographies(homs, meta)
M = np.tile(np.eye(3), (n, 1, 1)); ok = np.zeros(n, bool)
seg_of = {}
for s, g in homs.groupby("segment"):
    for f in range(int(g.frame.min()), int(g.frame.max()) + 1):
        seg_of[f] = s
for f in range(1, n):
    if f in Hs and f - 1 in Hs and seg_of.get(f) == seg_of.get(f - 1):
        Mf = np.linalg.inv(Hs[f]) @ Hs[f - 1]
        M[f] = Mf / Mf[2, 2]; ok[f] = True
np.savez_compressed(out / "camera.npz", kp_xy=np.zeros((n, 1, 2), np.float32), kp_conf=np.zeros((n, 1), np.float32), M=M, ok=ok)
print(f"Movimiento de cámara: {ok.mean():.1%} de los fotogramas")

py = sys.executable
if not a.no_stitch:
    r = subprocess.run([py, "stitch.py", a.clip, "--video", str(video), "--no-recompute"], cwd=ROOT,
                       capture_output=True, text=True)
    print("Unión de seguimiento:", r.stdout.strip().splitlines()[-1] if r.returncode == 0 else r.stderr[-400:])
subprocess.run([py, "analyze.py", str(video), "--reuse", "--no-auto-anchor"], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
subprocess.run([py, "export_web.py", a.clip, "--video", str(video)], cwd=ROOT, check=True)
print("Listo.")
