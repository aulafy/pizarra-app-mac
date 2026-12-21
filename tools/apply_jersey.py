"""Une los tramos de un mismo jugador por su dorsal (tools/jersey_ocr.py) y le pone nombre.

1. Tramos con el mismo equipo y dorsal que NO coinciden en el tiempo = el mismo jugador → una sola identidad.
   Si dos coinciden (imposible: no hay dos "10" del mismo equipo a la vez), se queda el de más votos.
2. Reescribe detections.csv (copia previa en detections_prejersey.csv), recalcula (analyze --reuse, export_web).
3. Nombres en la ficha del partido: con plantilla (dorsal + nombre), "10 · Nombre"; sin plantilla, "10" (el narrador
   dirá "the number ten"). No pisa nombres puestos a mano.
Uso: .venv/bin/python tools/apply_jersey.py <clip> [--no-recompute]
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analytics import biblioteca  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

ap = argparse.ArgumentParser(); ap.add_argument("clip"); ap.add_argument("--no-recompute", action="store_true")
a = ap.parse_args()
out = ROOT / "output" / a.clip
jer = {int(k): v for k, v in json.loads((out / "jersey.json").read_text()).items()}
pre = out / "detections_prejersey.csv"
if not pre.exists():
    shutil.copy(out / "detections.csv", pre)
dets = pd.read_csv(pre)
tracks = pd.read_csv(out / "tracks.csv", usecols=["track_id", "team_label", "frame"])
span = tracks.groupby("track_id").agg(team=("team_label", "first"), f0=("frame", "min"), f1=("frame", "max"))

# 1) agrupar por (equipo, dorsal) sin solapes; resolver conflictos por votos
groups, dropped = {}, 0
for tid, v in sorted(jer.items(), key=lambda kv: -kv[1]["votes"]):
    if tid not in span.index or span.loc[tid, "team"] not in ("A", "B"):
        continue
    key = (span.loc[tid, "team"], v["number"])
    mem = groups.setdefault(key, [])
    if any(min(span.loc[tid, "f1"], span.loc[m, "f1"]) - max(span.loc[tid, "f0"], span.loc[m, "f0"]) > 30 for m in mem):
        dropped += 1; continue                           # coincide en el tiempo con otro "mismo dorsal": lectura dudosa
    mem.append(tid)
mapping = {m: mem[0] for mem in groups.values() for m in mem}
print(f"dorsales: {len(groups)} jugadores · {len(mapping)} tramos unidos · {dropped} lecturas descartadas por conflicto")

dets["track_id_prejersey"] = dets["track_id"]
dets["track_id"] = dets["track_id"].map(lambda t: int(mapping.get(t, t)))
# tramos unidos que se pisan unos fotogramas: una sola detección por jugador y fotograma (la más segura)
dets = dets.sort_values("conf", ascending=False).drop_duplicates(["frame", "track_id"]).sort_values(["frame", "track_id"])
votes = dets.dropna(subset=["team_vote"]).groupby("track_id")["team_vote"].agg(lambda s: s.mode().iloc[0])
dets["team_vote"] = dets["track_id"].map(votes)
dets.to_csv(out / "detections.csv", index=False)
(out / "jersey_groups.json").write_text(json.dumps({f"{k[0]}{k[1]}": v for k, v in groups.items()}, indent=1))

if not a.no_recompute:
    video = ROOT / "uploads" / f"{a.clip}.mp4"
    subprocess.run([sys.executable, "analyze.py", str(video), "--reuse", "--no-auto-anchor"], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)

# 3) nombres: etiqueta nueva de cada grupo → "10 · Nombre" o "10"
players = pd.read_csv(out / "players.csv", usecols=["track_id", "label", "team"])
lab_of = dict(zip(players["track_id"], players["label"]))
with biblioteca.editar() as data:
    m = next(x for x in data if x.get("id") == a.clip)
    roster = m.get("roster") or {}
    names = dict(m.get("players") or {})
    added = 0
    for (team, num), mem in groups.items():
        lab = lab_of.get(mem[0])
        if not lab or names.get(lab):
            continue
        hit = next((e for e in roster.get(team, []) if e.get("num") == num), None)
        names[lab] = f"{num} · {hit['name']}" if hit else str(num)
        added += 1
    m["players"] = names
print(f"nombres puestos: {added} (con plantilla: {sum(1 for v in names.values() if '·' in v)})")
if not a.no_recompute:
    subprocess.run([sys.executable, "export_web.py", a.clip, "--video", str(ROOT / "uploads" / f"{a.clip}.mp4")], cwd=ROOT, check=True)
