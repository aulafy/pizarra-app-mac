"""EXPERIMENTAL, NO aplicar todavía (usar --dry-run): en e2b6 la mitad de los cambios caen en recortes movidos.

Corregir el equipo de los tramos largos por el color de la camiseta (después de unir_dorsal.py).

El voto de equipo del análisis falla en vídeo amateur: en e2b6 (blanco contra negro) 23 tramos blancos estaban en el
equipo oscuro y 7 oscuros en el blanco. Aquí se mide el pecho (Lab: brillo L y color a*, b*) en los recuadros más
grandes de cada tramo largo, se agrupan en dos con k-medias empezando por la mediana de cada equipo guardado y se
cambia de equipo solo un tramo que está claramente más cerca del otro grupo (margen MARGEN) y cerca de él (porteros
y árbitros, con otro color, se quedan como estaban).

Uso: .venv/bin/python tools/equipo_color.py <partido> [--video V] [--dry-run] [--hoja salida.jpg]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MIN_FR = 250        # solo tramos de al menos 10 s
NITIDEZ = 60.0      # varianza del laplaciano mínima del recorte (los movidos dan el color mezclado)
MARGEN = 12.0       # distancia Lab: tiene que estar este tanto más cerca del otro grupo
MAX_D = 14.0        # y a menos de esto de su centro (si no, es otro color: portero, árbitro)


def pecho(video: str, dets: pd.DataFrame, tids) -> dict[int, np.ndarray]:
    import cv2
    cap = cv2.VideoCapture(video); out = {}
    for t in tids:
        g = dets[dets.track_id == t]
        g = g.loc[(g.y2 - g.y1).sort_values(ascending=False).index[:12]]
        v = []
        for _, b in g.iterrows():
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(b.frame)); ok, im = cap.read()
            if not ok:
                continue
            h, w = b.y2 - b.y1, b.x2 - b.x1
            c = im[int(b.y1 + 0.2 * h):int(b.y1 + 0.5 * h), int(b.x1 + 0.25 * w):int(b.x1 + 0.75 * w)]
            if c.size and cv2.Laplacian(cv2.cvtColor(im[int(b.y1):int(b.y2), int(b.x1):int(b.x2)], cv2.COLOR_BGR2GRAY),
                                        cv2.CV_64F).var() > NITIDEZ and len(v) < 5:   # sin recortes movidos
                v.append(np.median(cv2.cvtColor(c, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(float), axis=0))
        if len(v) >= 3:
            v = np.array(v); v[:, 0] *= 0.5                # el brillo cuenta, pero menos (sombras)
            out[int(t)] = v
    return out


def cambios(dets: pd.DataFrame, video: str) -> tuple[dict[int, float], dict]:
    tv = dets.dropna(subset=["team_vote"]).groupby("track_id")["team_vote"].agg(lambda v: v.mode().iloc[0])
    largos = [t for t, n in dets.groupby("track_id").size().items() if n >= MIN_FR and t in tv.index]
    V = pecho(video, dets, largos)                               # tramo -> recortes (n, 3)
    X = {t: np.median(v, axis=0) for t, v in V.items()}
    ids = [t for t in X]
    if len(ids) < 8:
        return {}, dict(motivo="pocos tramos largos")
    M = np.array([X[t] for t in ids]); lab = np.array([tv[t] for t in ids])
    cen = np.array([np.median(M[lab == k], axis=0) for k in (0, 1)])
    for _ in range(10):                                           # k-medias (mediana) desde los equipos guardados
        d = np.linalg.norm(M[:, None] - cen[None], axis=2)
        asig = d.argmin(1)
        cen = np.array([np.median(M[asig == k], axis=0) if (asig == k).any() else cen[k] for k in (0, 1)])
    if np.linalg.norm(cen[0] - cen[1]) < 2 * MARGEN:
        return {}, dict(motivo="camisetas de color parecido", separacion=round(float(np.linalg.norm(cen[0] - cen[1])), 1))
    d = np.linalg.norm(M[:, None] - cen[None], axis=2)
    out = {}
    for i, t in enumerate(ids):
        k = int(lab[i]); o = 1 - k
        if d[i, o] + MARGEN < d[i, k] and d[i, o] < MAX_D:
            dv = np.linalg.norm(V[t][:, None] - cen[None], axis=2)  # cada recorte por separado: con desenfoque
            if (dv[:, o] + MARGEN / 2 < dv[:, k]).mean() >= 0.8:     # el color medio engaña; tienen que coincidir
                out[t] = float(o)
    return out, dict(tramos_largos=len(ids), cambios=len(out), separacion=round(float(np.linalg.norm(cen[0] - cen[1])), 1),
                     centros=[np.round(c, 0).tolist() for c in cen])


def hoja(video, dets, tids, dst):
    import cv2
    cap = cv2.VideoCapture(video); ims = []
    tv = dets.dropna(subset=["team_vote"]).groupby("track_id")["team_vote"].agg(lambda v: v.mode().iloc[0])
    for t in tids[:24]:
        g = dets[dets.track_id == t]; b = g.loc[(g.y2 - g.y1).idxmax()]
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(b.frame)); ok, im = cap.read()
        c = cv2.resize(im[int(b.y1):int(b.y2), int(b.x1):int(b.x2)], (80, 160))
        cv2.putText(c, f"{t}:{int(tv[t])}>", (2, 14), 0, 0.42, (0, 255, 255), 1); ims.append(c)
    while len(ims) % 12:
        ims.append(np.zeros_like(ims[0]))
    cv2.imwrite(dst, np.vstack([np.hstack(ims[i:i + 12]) for i in range(0, len(ims), 12)]))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("clip"); p.add_argument("--video"); p.add_argument("--dry-run", action="store_true"); p.add_argument("--hoja")
    a = p.parse_args()
    out = ROOT / "output" / a.clip
    dets = pd.read_csv(out / "detections.csv"); meta = json.loads((out / "meta.json").read_text())
    vp = a.video or meta.get("video_path"); vp = str(vp if Path(vp).is_absolute() else ROOT / vp)
    ch, diag = cambios(dets, vp)
    print("Equipo por color:", diag)
    if a.hoja and ch:
        hoja(vp, dets, list(ch), a.hoja)
    if a.dry_run or not ch:
        return
    if "team_vote_precolor" not in dets:
        dets["team_vote_precolor"] = dets["team_vote"]
    sel = dets.track_id.isin(list(ch))
    dets.loc[sel, "team_vote"] = dets.loc[sel, "track_id"].map(ch)
    dets.to_csv(out / "detections.csv", index=False)
    meta["equipo_color"] = diag; (out / "meta.json").write_text(json.dumps(meta, indent=2, default=float))
    if a.video:
        subprocess.run([sys.executable, "analyze.py", a.video, "--reuse"], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
        subprocess.run([sys.executable, "export_web.py", a.clip, "--video", a.video], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
