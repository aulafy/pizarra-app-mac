"""Recalcula solo el color de equipación de partidos ya analizados (sin volver a detectar ni recalcular métricas) y
actualiza la web. Útil cuando cambia analytics/pipeline.kit_colors_from_video.
Uso: .venv/bin/python tools/kit_refresh.py <clip> [<clip> ...]"""
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analytics.pipeline import KIT_COLORS_V, kit_colors_from_video  # noqa: E402

for clip in sys.argv[1:]:
    out = ROOT / "output" / clip
    meta = json.loads((out / "meta.json").read_text())
    video = ROOT / meta.get("video_path", f"uploads/{clip}.mp4")
    dets = pd.read_csv(out / "detections.csv", usecols=["frame", "track_id", "cls", "x1", "y1", "x2", "y2"])
    tr = pd.read_csv(out / "tracks.csv", usecols=["track_id", "team_label"]).drop_duplicates("track_id")
    kc = kit_colors_from_video(video, dets, dict(zip(tr["track_id"], tr["team_label"])))
    if len(kc) in (0, 2):
        meta["kit_colors"], meta["kit_colors_v"] = kc, KIT_COLORS_V
        (out / "meta.json").write_text(json.dumps(meta, indent=2, default=float))
    subprocess.run([sys.executable, "-W", "ignore", str(ROOT / "export_web.py"), clip, "--video", str(video)],
                   capture_output=True, text=True, cwd=ROOT)
    print(clip, kc or "iguales: colores por defecto")
