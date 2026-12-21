"""Clasificador de equipo por partido a partir de dataset/equipos (tools/dataset_equipos.py).

Histograma HSV del torso sin césped + regresión logística, entrenado solo con los recortes de ese partido (las
equipaciones cambian de un partido a otro). Mide con validación dejando fuera cada tramo entero (no recortes sueltos
del mismo jugador, que inflarían la cifra) y, con --proponer, sugiere etiqueta para los tramos con baja confianza.
No escribe en matches.json: solo informa.

Uso: .venv/bin/python tools/clasificador_equipos.py <partido> [--dst dataset/equipos] [--proponer]
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def rasgos(ruta: Path) -> np.ndarray | None:
    import cv2
    im = cv2.imread(str(ruta))
    if im is None:
        return None
    h, w = im.shape[:2]
    c = im[int(.15 * h):int(.55 * h), int(.2 * w):int(.8 * w)]
    hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)
    cesped = (hsv[..., 0] > 30) & (hsv[..., 0] < 90) & (hsv[..., 1] > 50)
    hh = cv2.calcHist([hsv], [0, 1, 2], (~cesped).astype(np.uint8), [8, 4, 4], [0, 180, 0, 256, 0, 256]).ravel()
    return np.sqrt(hh / hh.sum()) if hh.sum() >= 10 else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("partido"); ap.add_argument("--dst", default=str(ROOT / "dataset" / "equipos")); ap.add_argument("--proponer", action="store_true")
    ap.add_argument("--json", help="guardar las propuestas {label: etiqueta} aquí (para la pista de Equipos)")
    a = ap.parse_args()
    from sklearn.linear_model import LogisticRegression
    dst = Path(a.dst)
    filas = [r for r in csv.DictReader(open(dst / "indice.csv")) if r["partido"] == a.partido]
    X, y, tr, corr = [], [], [], []
    for r in filas:
        f = rasgos(dst / r["ruta"])
        if f is not None:
            X.append(f); y.append(r["etiqueta"]); tr.append(r["label"]); corr.append(r["corregida"] == "1")
    X, y, tr, corr = np.array(X), np.array(y), np.array(tr), np.array(corr)
    clases = sorted(set(y))
    if len(clases) < 2:
        print("hace falta más de una etiqueta"); return
    # validación dejando fuera cada tramo: voto de sus recortes
    aciertos, total, por_clase = 0, 0, defaultdict(lambda: [0, 0]); dudas = []
    for t in np.unique(tr):
        m = tr == t
        if len(set(y[~m])) < 2:
            continue
        clf = LogisticRegression(max_iter=500, C=2.0).fit(X[~m], y[~m])
        p = clf.predict_proba(X[m]).mean(0); k = clf.classes_[p.argmax()]
        real = y[m][0]; ok = k == real
        aciertos += ok; total += 1; por_clase[real][0] += ok; por_clase[real][1] += 1
        if not ok and p.max() >= 0.7 and not corr[m][0] and {real, k} == {"A", "B"}:  # porteros y árbitros: pocas muestras, no proponer
            dudas.append((t, real, k, round(float(p.max()), 2)))
    print(f"{a.partido}: {aciertos}/{total} tramos ({100 * aciertos / max(total, 1):.0f} %) dejando fuera cada tramo")
    print("  por etiqueta:", {k: f"{v[0]}/{v[1]}" for k, v in sorted(por_clase.items())})
    if a.json:
        import json
        Path(a.json).write_text(json.dumps({t: dict(de=r, a=k, p=p) for t, r, k, p in dudas}, ensure_ascii=False))
    if a.proponer and dudas:
        print(f"  {len(dudas)} tramos no corregidos que el clasificador ve de otra etiqueta (confianza ≥ 0,7):")
        for t, real, k, p in sorted(dudas, key=lambda d: -d[3])[:30]:
            print(f"    {t}: guardado {real} → ¿{k}? ({p})")


if __name__ == "__main__":
    main()
