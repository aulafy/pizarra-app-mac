"""Control de calidad de la calibración para un partido ya analizado (sin recalcular todo).
Uso: .venv/bin/python tools/calib_check.py <clip> [--export]"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analytics.calib_check import check  # noqa: E402
from analytics.profile import from_meta  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("clip"); ap.add_argument("--export", action="store_true")
a = ap.parse_args()
out = ROOT / "output" / a.clip
meta = json.loads((out / "meta.json").read_text())
z = np.load(out / "homs_final.npz")
r = check(ROOT / "uploads" / f"{a.clip}.mp4", {int(f): H for f, H in zip(z["frames"], z["H"])}, from_meta(meta))
meta["calibration_check"] = r
(out / "meta.json").write_text(json.dumps(meta, indent=2, default=float))
print(a.clip, r)
if a.export:
    subprocess.run([sys.executable, "export_web.py", a.clip, "--video", str(ROOT / "uploads" / f"{a.clip}.mp4")], cwd=ROOT, check=True)
