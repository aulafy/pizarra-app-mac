"""Une los tramos de seguimiento de un partido ya analizado y recalcula todo.

Usa el movimiento de cámara de output/<clip>/camera.npz (recalibrate.py) o, si no está, camera_flow.npz (análisis).
Las detecciones originales se conservan en detections_raw.csv.

Uso: .venv/bin/python stitch.py <clip> --video uploads/<clip>.mp4
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from analytics.stitch import appearance, kit_groups, sample_colors, split_switches, stitch, tracklet_table

ROOT = Path(__file__).parent


def signature_fn(video: str, dets: pd.DataFrame, n: int = 3):
    """Huellas SigLIP del final ("end") o el principio ("start") de cada tramo pedido: media de n recortes de la parte
    de arriba del jugador (como tests/eval_reid.py). El vídeo se lee en orden para no saltar miles de veces."""
    import cv2
    import torch
    from transformers import AutoProcessor, SiglipVisionModel
    from analytics.pipeline import SIGLIP_LOCAL
    name = str(SIGLIP_LOCAL) if SIGLIP_LOCAL.exists() else "google/siglip-base-patch16-224"
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    model = SiglipVisionModel.from_pretrained(name).to(dev).eval()
    proc = AutoProcessor.from_pretrained(name)
    by = {t: g.sort_values("frame") for t, g in dets.groupby("track_id")}

    def run(keys):
        want = {}                                            # fotograma -> [(clave, recuadro)]
        for tid, side in keys:
            g = by.get(tid)
            if g is None or g.empty:
                continue
            g = g.head(6) if side == "start" else g.tail(6)
            for r in g.iloc[np.linspace(0, len(g) - 1, min(n, len(g))).astype(int)].itertuples():
                want.setdefault(int(r.frame), []).append(((tid, side), (r.x1, r.y1, r.x2, r.y2)))
        cap = cv2.VideoCapture(video)
        crops, owners, pos = [], [], -1
        for f in sorted(want):
            if f - pos > 30 or f <= pos:
                cap.set(cv2.CAP_PROP_POS_FRAMES, f); pos = f - 1
            while pos < f - 1:
                cap.grab(); pos += 1
            ok, img = cap.read(); pos = f
            if not ok:
                continue
            for key, (x1, y1, x2, y2) in want[f]:
                x1, y1, x2, y2 = (max(0, int(v)) for v in (x1, y1, x2, y2))
                c = img[y1:y1 + max(8, int((y2 - y1) * .75)), x1:max(x1 + 4, x2)]
                if c.size >= 64:
                    crops.append(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)); owners.append(key)
        cap.release()
        acc = {}
        with torch.no_grad():
            for i in range(0, len(crops), 64):
                e = model(**proc(images=crops[i:i + 64], return_tensors="pt").to(dev)).pooler_output
                e = torch.nn.functional.normalize(e, dim=1).cpu().numpy()
                for k, v in zip(owners[i:i + 64], e):
                    acc.setdefault(k, []).append(v)
        out = {}
        for k, vs in acc.items():
            v = np.mean(vs, 0); out[k] = v / np.linalg.norm(v)
        return out
    return run


def camera_motion(out: Path, n_frames: int) -> tuple[np.ndarray, np.ndarray]:
    """Movimiento de cámara fotograma a fotograma (M[t]: píxeles de t-1 → t). De camera.npz (recalibrate.py) o, si no
    está, del flujo óptico que calcula siempre el análisis (camera_flow.npz, cada `stride` fotogramas: los intermedios
    se dejan quietos y el movimiento entero cae en el fotograma procesado)."""
    if (out / "camera.npz").exists():
        z = np.load(out / "camera.npz")
        return z["M"], z["ok"]
    z = np.load(out / "camera_flow.npz")
    M = np.tile(np.eye(3), (n_frames, 1, 1))
    ok = np.ones(n_frames, bool)
    for f, m, o in zip(z["frames"], z["M"], z["ok"]):
        if 0 <= int(f) < n_frames:
            M[int(f)] = m if o else np.eye(3)
            ok[int(f)] = bool(o)
    return M, ok

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("clip")
    p.add_argument("--video", required=True)
    p.add_argument("--no-recompute", action="store_true")
    p.add_argument("--signature", action="store_true", help="experimental: añadir la huella SigLIP y la estatura al coste (aún no mejora el examen de forma clara)")
    a = p.parse_args()
    out = ROOT / "output" / a.clip
    raw = out / "detections_raw.csv"
    if not raw.exists():
        shutil.copy(out / "detections.csv", raw)
    dets = pd.read_csv(raw)
    meta = json.loads((out / "meta.json").read_text())
    M, ok = camera_motion(out, int(meta["frames"]))

    print("Muestreando colores…", flush=True)
    colors = sample_colors(a.video, dets)
    first_new = int(dets["track_id"].max()) + 1
    dets = split_switches(dets, colors)
    from analytics.stitch import revote_split_teams
    por_recortes = "cortes" in (meta.get("team_split") or {})      # equipo ya decidido tramo a tramo (analytics/equipos.py)
    dets.attrs["team_revotes"] = 0 if por_recortes else revote_split_teams(dets, colors, first_new)
    print(f"Cortes por cambio de jugador dentro de un tramo: {dets.attrs['cuts']}")
    kit = kit_groups(colors)
    if por_recortes:                                         # nunca se unen dos equipos; los demás, por color
        eq = dets.groupby("track_id")["team_vote"].first()
        kit = {t: int(eq[t]) if t in eq and eq[t] == eq[t] else 10 + k for t, k in kit.items()}
    app = appearance(colors)
    tracks = tracklet_table(dets)
    sig = signature_fn(a.video, dets) if a.signature else None
    mapping, diag = stitch(dets, M, ok, meta["fps"], app, kit, sig_fn=sig)
    diag["switch_cuts"] = int(dets.attrs.get("cuts", 0))
    diag["team_revotes"] = int(dets.attrs.get("team_revotes", 0))
    print("Unión:", diag)

    # Cada cadena recibe un id nuevo; los tramos ignorados (muy cortos) conservan el suyo desplazado
    chain_ids = {c: i + 1 for i, c in enumerate(sorted(set(mapping.values())))}
    base = len(chain_ids) + 1
    dets["track_id_raw"] = pd.read_csv(raw)["track_id"]
    dets["track_id"] = [chain_ids[mapping[t]] if t in mapping else base + t for t in dets["track_id"]]
    # el equipo de la cadena por mayoría de sus votos
    votes = dets.dropna(subset=["team_vote"]).groupby("track_id")["team_vote"].agg(lambda v: v.mode().iloc[0])
    dets["team_vote"] = dets["track_id"].map(votes)
    # color de camiseta por track (comprobación de árbitros): media de sus tramos, pesada por detecciones
    # los colores de antes de unir van con detections_raw.csv: al repetir la unión, meta ya los tiene por cadena
    lab_raw = out / "track_lab_raw.json"
    if lab_raw.exists():
        lab = json.loads(lab_raw.read_text())
    else:
        lab = {} if meta.get("stitching") else meta.get("track_lab") or {}
        if lab:
            lab_raw.write_text(json.dumps(lab))
    if lab:
        new_lab = {}
        for tid, g in dets.groupby("track_id"):
            n = g["track_id_raw"].value_counts()
            v = [(np.asarray(lab[str(int(r))], float), c) for r, c in n.items() if str(int(r)) in lab]
            if v:
                new_lab[str(int(tid))] = [round(float(x), 2) for x in np.average([a for a, _ in v], axis=0,
                                                                               weights=[c for _, c in v])]
        meta["track_lab"] = new_lab
    dets.to_csv(out / "detections.csv", index=False)
    meta["stitching"] = diag
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=float))

    if not a.no_recompute:
        subprocess.run([sys.executable, "analyze.py", a.video, "--reuse"], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
        subprocess.run([sys.executable, "export_web.py", a.clip, "--video", a.video], cwd=ROOT, check=True)
