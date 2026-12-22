"""¿Acierta Pizarra el equipo de cada jugador en tu partido? Se etiquetan a mano 60 seguimientos y se compara.

1) .venv/bin/python research/equipos/medir.py <partido> --hoja
   Deja en output/<partido>/equipos_hoja.jpg 60 casillas numeradas con 3 recortes cada una (principio, mitad y final).
2) Escribe output/<partido>/equipos_verdad.txt: 60 grupos de 3 letras separados por espacios. La primera línea son las dos
   letras de los equipos (p. ej. «rn»); «o» = ninguno (árbitro, portero, público) y «-» = no se distingue.
3) .venv/bin/python research/equipos/medir.py <partido>

La hoja tiene recortes de personas: no la publiques."""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
CASILLAS = 60


def elegir(o: Path) -> list[dict]:
    d = pd.read_csv(o / "detections.csv")
    d = d[(d.y2 - d.y1 > 12) & (d.x2 - d.x1 > 5)]
    n = d["track_id"].value_counts().sort_index()
    n = n[n > 40]
    ids = np.random.default_rng(7).choice(n.index, min(CASILLAS, len(n)), replace=False, p=n / n.sum())
    out = []
    for t in ids:
        g = d[d["track_id"] == t].sort_values("frame")
        for r in g.iloc[np.linspace(0, len(g) - 1, 5).astype(int)[1:4]].itertuples():
            out.append(dict(frame=int(r.frame), x1=r.x1, y1=r.y1, x2=r.x2, y2=r.y2))
    return out


def hoja(video: Path, puntos: list[dict], destino: Path) -> None:
    cap, cel = cv2.VideoCapture(str(video)), {}
    for i in sorted(range(len(puntos)), key=lambda i: puntos[i]["frame"]):
        p = puntos[i]
        cap.set(cv2.CAP_PROP_POS_FRAMES, p["frame"])
        ok, img = cap.read()
        c = img[max(0, int(p["y1"])):int(p["y2"]), max(0, int(p["x1"])):int(p["x2"])] if ok else np.zeros((9, 9, 3), np.uint8)
        cel[i] = cv2.resize(c, (58, 130))
    cap.release()
    cas = []
    for j in range(0, len(puntos), 3):
        t = np.full((18, 174, 3), 30, np.uint8)
        cv2.putText(t, str(j // 3 + 1), (70, 14), 0, .5, (0, 255, 255), 1)
        cas.append(np.vstack([t, np.hstack([cel[j + k] for k in range(3)])]))
    while len(cas) % 10:
        cas.append(np.zeros_like(cas[0]))
    cv2.imwrite(str(destino), np.vstack([np.hstack(cas[a:a + 10]) for a in range(0, len(cas), 10)]))


def puntua(o: Path, puntos: list[dict], letras: str, verdad: list[str]) -> dict:
    """Compara con el resultado final (tracks.csv): por fotograma y recuadro, aunque los seguimientos hayan cambiado de número."""
    d, t = pd.read_csv(o / "detections.csv"), pd.read_csv(o / "tracks.csv")
    eq = t[t["role"].isin(["player", "goalkeeper"])].drop_duplicates("track_id").set_index("track_id")["team_label"].map(dict(A=0, B=1))
    por, R = dict(tuple(d.groupby("frame"))), []
    for p, a in zip(puntos, "".join(verdad)):
        q = por.get(p["frame"])
        if a == "-" or q is None:
            continue
        e = abs(q["x1"] - p["x1"]) + abs(q["y1"] - p["y1"])
        if e.min() <= 3:
            R.append(((letras + "o").index(a), eq.get(q.loc[e.idxmin(), "track_id"], np.nan)))
    R = np.array(R, float)
    j = R[:, 0] < 2
    y, z = R[j, 0], R[j, 1]
    if (z == 1 - y).sum() > (z == y).sum():                  # A y B no tienen por qué ir en el orden de tus letras
        z = 1 - z
    return dict(recortes=int(j.sum()), bien=round(float((z == y).mean()), 3), al_rival=round(float((z == 1 - y).mean()), 3),
                sin_equipo=round(float(np.isnan(z).mean()), 3), otros=int((~j).sum()),
                otros_dentro=round(float((~np.isnan(R[~j, 1])).mean()), 3) if (~j).any() else None)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("partido"); a.add_argument("--hoja", action="store_true"); a = a.parse_args()
    o = ROOT / "output" / a.partido
    if a.hoja:
        p = elegir(o)
        (o / "equipos_puntos.json").write_text(json.dumps(p))
        hoja(ROOT / "uploads" / f"{a.partido}.mp4", p, o / "equipos_hoja.jpg")
        print(o / "equipos_hoja.jpg")
    else:
        letras, *v = (o / "equipos_verdad.txt").read_text().split()
        p = json.loads((o / "equipos_puntos.json").read_text())
        if len("".join(v)) != len(p):
            raise SystemExit(f"Hay {len(''.join(v))} letras y hacen falta {len(p)}")
        print(json.dumps(puntua(o, p, letras, v), ensure_ascii=False))
