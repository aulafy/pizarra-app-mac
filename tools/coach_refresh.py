"""Regenera la capa de datos para entrenadores (analytics/coach.py) de un partido ya analizado, sin recalcular
detección ni métricas, y vuelve a exportar a la web. Uso: .venv/bin/python tools/coach_refresh.py <clip> [<clip>…]"""
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analytics.coach import enrich  # noqa: E402
from analytics.profile import from_meta  # noqa: E402

for clip in sys.argv[1:]:
    out = ROOT / "output" / clip
    meta = json.loads((out / "meta.json").read_text())
    ev = pd.read_csv(out / "events.csv")
    ev = ev.drop(columns=[c for c in ("from_role", "to_role") if c in ev.columns])
    mom = json.loads((out / "moments.json").read_text())
    add = enrich(out, pd.read_csv(out / "tracks.csv"), pd.read_csv(out / "ball.csv"), pd.read_csv(out / "possession.csv"),
                 ev, mom["moments"], mom.get("thresholds", {}), meta, from_meta(meta))
    sp = out / "summary.json"
    summ = json.loads(sp.read_text()); summ.update(add); sp.write_text(json.dumps(summ, indent=2, ensure_ascii=False, default=float))
    video = ROOT / "uploads" / f"{clip}.mp4"
    subprocess.run([sys.executable, "export_web.py", clip, "--video", str(video)], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
    print(clip, {t: v.get("formation") for t, v in add["roles"].items()}, flush=True)
