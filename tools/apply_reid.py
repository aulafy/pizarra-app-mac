"""Limpia identidades y une huecos largos en un partido ya analizado, y recalcula todo.

1. Quita a quien está casi siempre fuera del campo (banquillo, calentamiento, la red de la portería).
2. Pasa a portero los tramos con equipación de portero que el detector llamó jugador (huella SigLIP).
3. Une tramos de un mismo jugador separados hasta 2 min (analytics/reid.py).
4. Reescribe detections.csv (copia previa en detections_prereid.csv), analyze.py --reuse y export_web.py.

Requiere output/<clip>/reid_embed.npz (tools/reid_embed.py).
Uso: .venv/bin/python tools/apply_reid.py <clip> [--no-recompute]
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
from analytics import reid as R  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("clip"); p.add_argument("--w-app", type=float, default=1.0); p.add_argument("--no-recompute", action="store_true")
a = p.parse_args()
out = ROOT / "output" / a.clip
meta = json.loads((out / "meta.json").read_text())
fps = meta["fps"]
from analytics.profile import from_meta  # noqa: E402
P = from_meta(meta)                                     # medidas del campo del partido

# siempre se parte de las detecciones anteriores a esta herramienta (se puede repetir sin acumular)
pre = out / "detections_prereid.csv"
if not pre.exists():
    shutil.copy(out / "detections.csv", pre)
dets = pd.read_csv(pre)
tracks = pd.read_csv(out / "tracks.csv")
if (out / "reid_meta.json").exists():          # tracks.csv ya es de una pasada anterior: recalcular desde pre
    sys.exit("tracks.csv ya incluye la re-identificación: vuelve a ejecutar analyze.py --reuse sobre "
             "detections_prereid.csv antes de repetir (o borra reid_meta.json si sabes lo que haces)")
z = np.load(out / "reid_embed.npz")
emb = {int(t): e for t, e in zip(z["track_id"], z["emb"])}
n = int(meta["frames"])

before = R.concentration(tracks, None, fps)
drop, to_gk, diag_clean = R.clean_identities(tracks, emb, L=P.length, W=P.width)
print("Limpieza:", diag_clean)

t2 = tracks[~tracks["track_id"].isin(drop)].copy()
gk = t2["track_id"].isin(list(to_gk))
t2.loc[gk, "role"] = "goalkeeper"
t2.loc[gk, "team_label"] = t2.loc[gk, "track_id"].map(to_gk)
tab = R.chain_table(t2, fps, n, L=P.length, W=P.width)
mapping, diag_link = R.link(tab, fps, emb=emb, w_app=a.w_app)
print("Unión:", diag_link)
after = R.concentration(t2, mapping, fps)

# detecciones: quitar, cambiar a portero (cls 1) y renumerar por cadena
GOALKEEPER = 1
dets = dets[~dets["track_id"].isin(drop)].copy()
dets.loc[dets["track_id"].isin(list(to_gk)), "cls"] = GOALKEEPER
dets["track_id_prereid"] = dets["track_id"]
dets["track_id"] = dets["track_id"].map(lambda x: int(mapping.get(x, x)))
votes = dets.dropna(subset=["team_vote"]).groupby("track_id")["team_vote"].agg(lambda v: v.mode().iloc[0])
dets["team_vote"] = dets["track_id"].map(votes)
dets.to_csv(out / "detections.csv", index=False)

info = dict(clean=diag_clean, link=diag_link, before=before, after=after, w_app=a.w_app)
meta["reid"] = info
(out / "meta.json").write_text(json.dumps(meta, indent=2, default=float))
(out / "reid_meta.json").write_text(json.dumps(info, indent=2, default=float))
print("Antes:", before); print("Después:", after)

if not a.no_recompute:
    video = ROOT / "uploads" / f"{a.clip}.mp4"
    subprocess.run([sys.executable, "analyze.py", str(video), "--reuse", "--no-auto-anchor"], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
    subprocess.run([sys.executable, "export_web.py", a.clip, "--video", str(video)], cwd=ROOT, check=True)
