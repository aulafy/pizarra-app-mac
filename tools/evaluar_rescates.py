"""Cruza la revisión dirigida con los candidatos originales. Nunca genera marcas ciegas."""
import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

POSITIVO = "Balón en juego"
EXCLUIR = {"Dudoso", "Pendiente"}
CLASES = EXCLUIR | {POSITIVO, "Otro balón", "Bota o jugador", "Fondo o línea"}


def leer(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def validar(samples, labels):
    candidates = {s["id"]:s for s in samples if s["historico"] is None and s["rescate"] is not None}
    result = []
    for label in labels:
        key = label["id"]
        sample = candidates.pop(key, None)
        if sample is None or label["revision"] not in CLASES:
            raise ValueError(f"ID duplicado, desconocido o etiqueta no válida: {key}")
        if not math.dist(sample["rescate"], [float(label["x"]),float(label["y"])]) <= .01:
            raise ValueError(f"Coordenadas distintas para {key}")
        result.append(dict(sample, revision=label["revision"]))
    if candidates:
        raise ValueError("Faltan candidatos en el CSV")
    return result


def cerca_pie(x, y, boxes):
    for x1,y1,x2,y2 in boxes:
        h = y2-y1
        if h>0 and x1<=x<=x2 and y2-.25*h<=y<=y2+.05*h:
            return True
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("base","banco","csv","salida"):
        parser.add_argument(key,type=Path)
    args = parser.parse_args()
    rows = validar(json.loads((args.banco/"rescate.json").read_text()),leer(args.csv))
    boxes = defaultdict(list)
    for mid in {s["partido"] for s in rows}:
        frames = {s["frame"] for s in rows if s["partido"]==mid}
        for box in leer(args.base/"output"/mid/"detections.csv"):
            f = int(box["frame"])
            if f in frames and int(box["cls"]) in (1,2,3):
                boxes[mid,f].append([float(box[k]) for k in ("x1","y1","x2","y2")])
    for s in rows:
        detections = boxes[s["partido"],s["frame"]]
        s["cajas"] = len(detections)
        s["zona_pies"] = cerca_pie(*s["rescate"], detections)
    print(Counter(r["revision"] for r in rows))
    for group in ("total","desarrollo","prueba","regional"):
        valid = [s for s in rows if s["revision"] not in EXCLUIR and group in ("total",s["grupo"])]
        for name, keep in [
            ("original",lambda s:True),
            ("sin_pies",lambda s:not s["zona_pies"]),
            ("confianza",lambda s:s["conf_rescate"]>=.6),
            ("combinado",lambda s:s["conf_rescate"]>=.6 and not s["zona_pies"])]:
            selected = [s for s in valid if keep(s)]
            hits = sum(s["revision"]==POSITIVO for s in selected)
            print(group,name,hits,len(selected)-hits,"botas",sum(s["revision"]=="Bota o jugador" for s in selected))
    with args.salida.open("w",encoding="utf-8-sig",newline="") as f:
        writer = csv.DictWriter(f, fieldnames="id grupo frame segundos conf_rescate cajas zona_pies revision".split(),
                                extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    main()
