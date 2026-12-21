"""Recortes etiquetados (equipo / portero / árbitro / no jugador) a partir de las correcciones de «Revisar equipos».

Cada partido con `track_roles` en web/data/matches.json da recortes de los tramos corregidos (y, como negativos de
la confusión, de los no corregidos con el mismo origen) para entrenar un clasificador de equipo por partido.
Las etiquetas son relativas al partido: A = equipación clara, B = oscura (la del entrenador al corregir).

Sale en dataset/equipos/<partido>/<etiqueta>/<label>_<frame>.jpg y un indice.csv. Es local y privado: son recortes
de jugadores (a menudo menores); no se sube a ningún sitio.

Uso: .venv/bin/python tools/dataset_equipos.py [--por-tramo 6] [--solo-corregidos] [partido ...]
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def auto(t: dict) -> str:
    r = t.get("role")
    return "REF" if r == "referee" else "GK" if r == "goalkeeper" else t["team"] if t.get("team") in ("A", "B") else "X"


def etiquetas(data: dict, roles: dict, solo_corregidos: bool) -> dict[int, tuple[str, bool]]:
    """track index -> (etiqueta, corregida). Sin --solo-corregidos, los tramos largos no tocados cuentan como
    confirmados solo si el entrenador corrigió algo en ese partido (señal de que lo revisó)."""
    out = {}
    for i, t in enumerate(data["tracks"]):
        if t["label"] in roles:
            out[i] = (roles[t["label"]], True)
        elif roles and not solo_corregidos and (t.get("n") or 0) >= 250:
            out[i] = (auto(t), False)
    return out


def recortes(data: dict, video: Path, sel: dict, por_tramo: int, dst: Path, pid: str) -> list[dict]:
    import cv2
    import numpy as np
    W, H = data["meta"]["width"], data["meta"]["height"]
    cajas: dict[int, list] = {}
    for f, bs in enumerate(data["boxes"]):
        for b in bs or []:
            if b[0] in sel:
                cajas.setdefault(b[0], []).append((f, b))
    cap = cv2.VideoCapture(str(video)); sx, sy = cap.get(3) / W, cap.get(4) / H
    filas = []
    for i, lst in cajas.items():
        lab, corr = sel[i]
        lst = sorted(lst, key=lambda fb: fb[1][4] - fb[1][2], reverse=True)[: max(por_tramo * 4, por_tramo)]
        lst = [lst[k] for k in np.linspace(0, len(lst) - 1, min(por_tramo, len(lst))).astype(int)]
        for f, b in lst:
            cap.set(cv2.CAP_PROP_POS_FRAMES, f); ok, im = cap.read()
            if not ok:
                continue
            x1, y1, x2, y2 = int(b[1] * sx), int(b[2] * sy), int(b[3] * sx), int(b[4] * sy)
            c = im[max(0, y1):y2, max(0, x1):x2]
            if c.size == 0 or (y2 - y1) < 40:
                continue
            p = dst / pid / lab / f"{data['tracks'][i]['label']}_{f}.jpg"
            p.parent.mkdir(parents=True, exist_ok=True); cv2.imwrite(str(p), c)
            filas.append(dict(partido=pid, etiqueta=lab, corregida=int(corr), label=data["tracks"][i]["label"],
                              frame=f, ruta=str(p.relative_to(dst))))
    return filas


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("partidos", nargs="*"); ap.add_argument("--por-tramo", type=int, default=6)
    ap.add_argument("--solo-corregidos", action="store_true"); ap.add_argument("--dst", default=str(ROOT / "dataset" / "equipos"))
    ap.add_argument("--todos", action="store_true", help="sin correcciones: todos los tramos largos con su etiqueta automática")
    ap.add_argument("--roles", help="JSON {label: etiqueta} para probar sin tocar matches.json (con un solo partido)")
    a = ap.parse_args()
    dst = Path(a.dst); matches = {m["id"]: m for m in json.loads((ROOT / "web/data/matches.json").read_text())}
    ids = a.partidos or [k for k, m in matches.items() if m.get("track_roles")]
    filas = []
    for pid in ids:
        roles = json.loads(a.roles) if a.roles else (matches.get(pid, {}).get("track_roles") or {})
        if not roles and a.todos:
            roles = {"__revisado__": "X"}                       # activa los tramos largos sin corregir ninguno
        if not roles:
            print(pid, "sin correcciones"); continue
        data = json.loads((ROOT / "web/data" / f"{pid}.json").read_text())
        sel = etiquetas(data, roles, a.solo_corregidos)
        f = recortes(data, ROOT / "web/data" / f"{pid}.mp4", sel, a.por_tramo, dst, pid)
        print(pid, f"{len(sel)} tramos, {len(f)} recortes,", {k: sum(r['etiqueta'] == k for r in f) for k in ('A', 'B', 'GK', 'REF', 'X')})
        filas += f
    if filas:
        dst.mkdir(parents=True, exist_ok=True)
        with open(dst / "indice.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(filas[0])); w.writeheader(); w.writerows(filas)


if __name__ == "__main__":
    main()
