"""Banco local de cobertura y revisión ciega. No modifica los partidos."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import time

# Lista explícita para excluir demostraciones, TV y simulaciones.
PARTIDOS = {
    "p20261124_043556_14f4": "desarrollo",
    "p20261124_043557_dd1a": "desarrollo",
    "p20261124_043559_e2b6": "prueba",
    "p20261124_043600_7ec8": "desarrollo",
    "p20261123_232640_000b": "prueba",
    "p20261123_232641_3b53": "desarrollo",
    "p20261121_144113_c438": "regional",
}


def filas(path):
    with path.open(encoding="utf-8-sig") as f:
        yield from csv.DictReader(f)


def guardar(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def huella(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resumen(folder, title, group, n, fps):
    detected = {int(r["frame"]): [float(r["x_px"]), float(r["y_px"])]
                for r in filas(folder/"ball.csv") if r["detected"].lower() in ("true", "1")}
    if any(f < 0 or f >= n for f in detected):
        raise ValueError(folder)
    bounds = [-1, *sorted(detected), n]
    longest = max(b-a-1 for a,b in zip(bounds, bounds[1:]))
    events = list(filas(folder/"events.csv"))
    return dict(id=folder.name, partido=title, grupo=group, frames=n, fps=fps,
                balon_detectado_pct=round(100*len(detected)/n, 2),
                mayor_hueco_s=round(longest/fps, 2),
                pases=sum(e["type"]=="pass" for e in events),
                perdidas=sum(e["type"]=="turnover" for e in events)), detected


def evaluar(samples, labels, tol):
    known = {r["id"]:r for r in samples}
    seen = set()
    totals = {}
    for label in labels:
        key = label["id"]
        if key in seen or key not in known:
            raise ValueError("Muestra repetida o desconocida: "+key)
        seen.add(key)
        row = known[key]
        if label["estado"] == "dudoso":
            continue
        if label["estado"] not in ("visible","ausente"):
            raise ValueError(key)
        visible = label["estado"]=="visible"
        if visible:
            xy = [float(label[k]) for k in ("x","y")]
            if not all(0 <= v < row[k] for v,k in zip(xy,("width","height"))):
                raise ValueError(key)
        for model in ("historico","coreml","rescate"):
            if model not in row:
                continue
            pred = row[model]
            hit = visible and pred is not None and math.dist(pred,xy) <= tol
            t = totals.setdefault((row["grupo"],model),[0,0,0])
            t[0] += int(hit)
            t[1] += int(pred is not None and not hit)
            t[2] += int(visible and not hit)
    for (group,model),(tp,fp,fn) in totals.items():
        yield dict(grupo=group, modelo=model, aciertos=tp, falsos=fp, omitidos=fn,
                   precision=tp/(tp+fp) if tp+fp else None, sensibilidad=tp/(tp+fn) if tp+fn else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raiz",type=Path)
    parser.add_argument("salida",type=Path)
    parser.add_argument("--modelo",type=Path)
    parser.add_argument("--marcas",type=Path)
    parser.add_argument("--rescate",action="store_true")
    args = parser.parse_args()
    base, out = args.raiz, args.salida
    if args.rescate or args.marcas:
        samples = json.loads((out/("rescate.json" if args.rescate else "muestras.json")).read_text())
    if args.rescate and not args.marcas:
        render(out, list(filas(out/"resumen.csv")), samples)
        return
    if args.marcas:
        scores = list(evaluar(samples, filas(args.marcas), 15))
        if not scores:
            parser.error("No hay marcas evaluables")
        guardar(out/"evaluacion.csv",scores)
        print(scores)
        return
    if not args.modelo or not args.modelo.exists():
        parser.error("Falta --modelo local")
    import cv2
    import ultralytics
    model = ultralytics.YOLO(str(args.modelo),task="detect")
    titles = {m["id"]:m["title"] for m in json.loads((base/"web/data/matches.json").read_text())}
    (out/"frames").mkdir(parents=True,exist_ok=True)
    stats, samples, files = [], [], {}
    for mid, group in PARTIDOS.items():
        src = base/"output"/mid
        meta = json.loads((src/"meta.json").read_text())
        n, fps, stride = meta["frames"],meta["fps"],meta["frame_stride"]
        video = base/"uploads"/meta["video"]
        cap = cv2.VideoCapture(str(video))
        if int(cap.get(7)) != n or abs(cap.get(5)-fps) > .05:
            raise ValueError(f"Vídeo incompatible: {mid}")
        files[mid] = huella(video)
        if len(set(files.values())) != len(files):
            raise ValueError("Vídeo duplicado")
        summary, detected = resumen(src,titles[mid],group,n,fps)
        stats.append(summary)
        for variant in sorted(src.parent.glob(mid+"_demo*")):
            other = json.loads((variant/"meta.json").read_text())
            if all(other[k]==meta[k] for k in ("frames","fps","video")):
                stats.append(resumen(variant,titles[variant.name],"variante",n,fps)[0])
        for i in range(20):
            frame = int((i+.5)*n/20/stride)*stride
            cap.set(cv2.CAP_PROP_POS_FRAMES,frame)
            ok, image = cap.read()
            if not ok or round(cap.get(1)) != frame+1:
                raise ValueError((mid,frame))
            key = f"{mid}-{frame}"
            if not cv2.imwrite(str(out/"frames"/(key+".jpg")),image,[cv2.IMWRITE_JPEG_QUALITY,96]):
                raise IOError(key)
            t = time.perf_counter()
            result = model(image,conf=.1,imgsz=1024,verbose=False)[0]
            elapsed = round(1000*(time.perf_counter()-t),2)
            if result.names[0] != "ball" or result.names[2] != "player":
                raise ValueError(result.names)
            boxes = result.boxes
            balls = boxes[boxes.cls==0]
            pred = balls.xywh[int(balls.conf.argmax()),:2].tolist() if len(balls) else None
            samples.append(dict(id=key, partido=mid, grupo=group, frame=frame, segundos=round(frame/fps,2),
                                width=image.shape[1], height=image.shape[0], historico=detected.get(frame),
                                coreml=pred, jugadores=int((boxes.cls==2).sum()), ms=elapsed))
        cap.release()
        print(mid,summary["balon_detectado_pct"],flush=True)
    guardar(out/"resumen.csv",stats)
    (out/"muestras.json").write_text(json.dumps(samples,indent=1))
    manifest = dict(videos=files, ultralytics=ultralytics.__version__,conf=.1,imgsz=1024,
                    pesos={str(p.relative_to(args.modelo)):huella(p) for p in args.modelo.rglob("*") if p.is_file()},
                    mediana_ms=statistics.median(s["ms"] for s in samples[1:]))
    (out/"manifest.json").write_text(json.dumps(manifest,indent=1))
    render(out, stats, samples)


def render(out, stats, samples):
    template = Path(__file__).with_suffix(".html").read_text()
    payload = json.dumps([stats,samples],ensure_ascii=False).replace("<","\\u003c")
    (out/"index.html").write_text(template.replace("/*DATA*/",payload))


if __name__=="__main__":
    main()
