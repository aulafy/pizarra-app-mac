"""Reclasifica los equipos por el color de la camiseta (Lab, canales a*/b* con poco peso a la luminosidad), usando
solo a los jugadores que están DENTRO del campo y se ven bastante.

Motivo: el clasificador de equipos (SigLIP + 2 grupos) se entrena con todas las personas que se ven, grada y
banquillo incluidos; en vídeo amateur eso mezcla una equipación con el público (Torneo F7: 79 % / 21 %).
Pasos: por tramo, hasta 6 recortes del torso → color mediano en Lab → KMeans(3) (2 equipos + "otros": porteros,
árbitros, petos) → los dos grupos más poblados son los equipos (A = el más claro). Solo se aplica si mejora el
equilibrio o si el reparto actual es imposible.
Uso: .venv/bin/python tools/relabel_teams.py <clip> [--apply]
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analytics.profile import from_meta  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("clip"); ap.add_argument("--apply", action="store_true")
ap.add_argument("--min-frames", type=int, default=20); ap.add_argument("--sheet", default=None)
a = ap.parse_args()
out = ROOT / "output" / a.clip
meta = json.loads((out / "meta.json").read_text())
P = from_meta(meta)
tr = pd.read_csv(out / "tracks.csv", usecols=["frame", "track_id", "x", "y", "role", "team_label", "estimated"])
tr = tr[~tr["estimated"].astype(bool) & (tr["role"] == "player")]
inside = (tr["x"].between(0, P.length)) & (tr["y"].between(0, P.width))
share_in = inside.groupby(tr["track_id"]).mean()
nfr = tr.groupby("track_id").size()
cand = share_in.index[(share_in > 0.8) & (nfr >= a.min_frames)]
dets = pd.read_csv(out / "detections.csv", usecols=["frame", "track_id", "x1", "y1", "x2", "y2"])
dets = dets[dets["track_id"].isin(cand)]
dets["h"] = dets["y2"] - dets["y1"]
picks = []
for tid, g in dets.groupby("track_id"):
    g = g.sort_values("frame")
    for idx in np.array_split(np.arange(len(g)), min(6, len(g))):
        part = g.iloc[idx]; picks.append(part.loc[part["h"].idxmax()])
picks = pd.DataFrame(picks).sort_values("frame")
cap = cv2.VideoCapture(str(ROOT / "uploads" / f"{a.clip}.mp4"))
cols, cur, got, img = {}, -1, -1, None
for r in picks.itertuples():
    f = int(r.frame)
    while cur < f:                                       # lectura secuencial (saltar fotograma a fotograma es lentísimo)
        if not cap.grab():
            break
        cur += 1
    if cur != f:
        break
    if got != f:
        ok, img = cap.retrieve(); got = f
        if not ok:
            continue
    x1, y1, x2, y2 = (int(max(0, v)) for v in (r.x1, r.y1, r.x2, r.y2))
    h, w = y2 - y1, x2 - x1
    torso = img[y1 + int(0.18 * h):y1 + int(0.5 * h), x1 + int(0.25 * w):x2 - int(0.25 * w)]
    if torso.size < 12:
        continue
    lab = cv2.cvtColor(torso, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(float)
    hsv = cv2.cvtColor(torso, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    grass = (hsv[:, 0] > 30) & (hsv[:, 0] < 90) & (hsv[:, 1] > 60)        # fuera píxeles de césped
    if (~grass).sum() < 6:
        continue
    px_ = lab[~grass]
    # además del color mediano: proporción de píxeles oscuros y variación del brillo (rayas / franjas frente a liso)
    cols.setdefault(int(r.track_id), []).append(np.r_[np.median(px_, axis=0), (px_[:, 0] < 70).mean() * 100, px_[:, 0].std()])
tids = [t for t, v in cols.items() if len(v) >= 2]
XA = np.array([np.median(cols[t], axis=0) for t in tids])
X = XA[:, :3]
F = np.c_[X[:, 0] * 0.35, X[:, 1], X[:, 2], XA[:, 3] * 0.4, XA[:, 4] * 0.5]   # poco peso a la luminosidad
km = KMeans(3, n_init=10, random_state=0).fit(F)
sizes = np.bincount(km.labels_, minlength=3)
order = np.argsort(-sizes)[:2]                                             # los dos grupos más grandes = equipos
# Si un grupo queda ENTRE los otros dos (cerca del segmento que los une), no es una tercera equipación: es una
# mezcla de las dos con otra luz (sombra, sol). Sus jugadores van a la equipación más cercana y los equipos son
# los dos grupos de los extremos. Así no se queda fuera una equipación entera (pasó con naranja / granate).
C3 = km.cluster_centers_
labels = km.labels_.copy()
for mid in range(3):
    ka, kb = [k for k in range(3) if k != mid]
    ab = C3[kb] - C3[ka]; t = float(np.clip((C3[mid] - C3[ka]) @ ab / max(ab @ ab, 1e-9), 0, 1))
    off = np.linalg.norm(C3[mid] - (C3[ka] + t * ab))
    if 0.15 < t < 0.85 and off < 0.25 * np.linalg.norm(ab):
        idx = labels == mid
        da = np.linalg.norm(F[idx] - C3[ka], axis=1); db = np.linalg.norm(F[idx] - C3[kb], axis=1)
        labels[idx] = np.where(da <= db, ka, kb)
        order = np.array([ka, kb]); sizes = np.bincount(labels, minlength=3)
        print(f"grupo {mid} es mezcla de {ka} y {kb} (t={t:.2f}): se reparte entre los dos")
        break
km.labels_ = labels
light = order[np.argmax([X[km.labels_ == c, 0].mean() for c in order])]
new = {}
for t, lab_ in zip(tids, km.labels_):
    if lab_ in order:
        new[t] = "A" if lab_ == light else "B"
old = tr.drop_duplicates("track_id").set_index("track_id")["team_label"]
agree = np.mean([old.get(t) == v for t, v in new.items()]) if new else 0
wA_old = (tr[tr["track_id"].isin(new)]["team_label"] == "A").mean()
wA_new = np.mean([new[t] == "A" for t in tr[tr["track_id"].isin(new)]["track_id"]])
cent = [cv2.cvtColor(np.uint8([[X[km.labels_ == c].mean(axis=0)]]), cv2.COLOR_LAB2BGR)[0, 0][::-1].tolist() for c in range(3)]
print(f"tramos usados {len(tids)} · grupos {sizes.tolist()} (colores RGB {cent}) · equipos = grupos {order.tolist()}")
print(f"reparto A antes {wA_old:.2f} → ahora {wA_new:.2f} · coincidencia con la clasificación anterior {agree:.2f}")
if a.sheet:                                            # hoja de comprobación: recortes con el equipo nuevo
    rng = np.random.default_rng(0); tiles = []
    sel = rng.choice(list(new), min(24, len(new)), replace=False)
    cap2 = cv2.VideoCapture(str(ROOT / "uploads" / f"{a.clip}.mp4"))
    for t in sel:
        g = dets[dets["track_id"] == t]; r = g.loc[g["h"].idxmax()]
        cap2.set(cv2.CAP_PROP_POS_FRAMES, int(r["frame"])); ok, im = cap2.read()
        x1, y1, x2, y2 = (int(max(0, v)) for v in (r["x1"], r["y1"], r["x2"], r["y2"]))
        c = cv2.resize(im[y1:y2, x1:x2], (60, 110)); lab_ = np.full((18, 60, 3), 30, np.uint8)
        cv2.putText(lab_, new[t], (22, 14), 0, .5, (0, 255, 255), 1); tiles.append(np.vstack([c, lab_]))
    cv2.imwrite(a.sheet, np.vstack([np.hstack(tiles[i:i + 12]) for i in range(0, len(tiles) - len(tiles) % 12, 12)]))
if a.apply:
    d = pd.read_csv(out / "detections.csv")
    m = {t: (0.0 if v == "A" else 1.0) for t, v in new.items()}
    d.loc[d["track_id"].isin(m), "team_vote"] = d.loc[d["track_id"].isin(m), "track_id"].map(m)
    d.to_csv(out / "detections.csv", index=False)
    meta["team_relabel"] = dict(tracks=len(new), share_A=round(float(wA_new), 2), agree=round(float(agree), 2))
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=float))
    print("aplicado a detections.csv (vuelve a calcular con analyze.py --reuse)")
