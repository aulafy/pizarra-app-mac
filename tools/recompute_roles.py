"""Rehace solo los puestos y lo que depende de ellos (roles.json, roles_frames.csv, pases por puesto, estilo) con los
CSV ya calculados, sin volver a pasar por el vídeo, y la exportación web (con alineaciones oficiales si las hay).
Uso: .venv/bin/python tools/recompute_roles.py <id> [<id> ...]"""
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analytics import tactics as _tac  # noqa: E402
from analytics.coach import enrich  # noqa: E402
from analytics.profile import from_meta  # noqa: E402

for clip in sys.argv[1:]:
    out = ROOT / "output" / clip
    meta = json.loads((out / "meta.json").read_text())
    tracks = pd.read_csv(out / "tracks.csv"); ball = pd.read_csv(out / "ball.csv")
    pos = pd.read_csv(out / "possession.csv"); events = pd.read_csv(out / "events.csv")
    mom = json.loads((out / "moments.json").read_text())
    summ = json.loads((out / "summary.json").read_text())
    summ.update(enrich(out, tracks, ball, pos, events, mom["moments"], mom.get("thresholds") or _tac.TH, meta, from_meta(meta)))
    (out / "summary.json").write_text(json.dumps(summ, indent=2, ensure_ascii=False, default=float))
    video = meta.get("video_path") or str(ROOT / "uploads" / f"{clip}.mp4")
    r = subprocess.run([sys.executable, "-W", "ignore", str(ROOT / "export_web.py"), clip, "--video", video],
                       capture_output=True, text=True, cwd=ROOT)
    print(clip, r.stdout.strip()[-120:] or r.stderr.strip()[-400:])
