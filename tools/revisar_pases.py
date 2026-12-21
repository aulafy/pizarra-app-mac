"""Revisión local de eventos con release_s, vídeo y tobillos. Mismos argumentos que comparar_pose sin --n."""
import argparse
import csv
from html import escape
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
from comparar_pose import pose2d, vitpose


def rows(path):
    with path.open() as f:
        yield from csv.DictReader(f)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("partido", "video", "modelo", "salida"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--rtm", type=Path, default=pose2d.POSE_ONNX)
    a = parser.parse_args()
    src, out = a.partido, a.salida
    meta = json.loads((src/"meta.json").read_text())
    fps = meta["fps"]
    cap = cv2.VideoCapture(str(a.video))
    if (cap.get(3), cap.get(4)) != (meta["width"], meta["height"]) or abs(cap.get(5)-fps) > .05:
        parser.error("Vídeo incompatible")
    events = [e for e in rows(src/"events.csv") if e["type"] == "pass" and e.get("release_s")]
    if not events:
        parser.error("Sin pases con tiempo de salida")
    ids = {r["label"]: r["track_id"] for r in rows(src/"players.csv")}
    ball = {int(r["frame"]): r for r in rows(src/"ball.csv") if r["detected"] == "True"}
    boxes = {(int(r["frame"]), r["track_id"]): [float(r[k]) for k in ("x1","y1","x2","y2")]
             for r in rows(src/"detections.csv")}
    pose2d.POSE_ONNX = a.rtm
    models = [pose2d.EstimadorPose(False), vitpose(a.modelo)]
    out.mkdir(exist_ok=True, parents=True)
    records, cards = [], []
    radius = round(.2*fps)
    for e in events:
        start, end = round(float(e["release_s"])*fps), int(e["frame"])
        if not 0 <= start <= end < meta["frames"]:
            raise ValueError(e)
        first = max(0, start-round(fps))
        name = f"p{end}"
        subprocess.run(["ffmpeg","-loglevel","error","-y","-ss",str(first/fps),"-i",str(a.video),
                        "-t",str((end-first)/fps+1),"-an","-vf","scale=960:-2","-c:v","libx264",
                        "-preset","veryfast","-pix_fmt","yuv420p",str(out/f"{name}.mp4")], check=True)
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, start-radius))
        samples = [[], []]
        for f in range(max(0, start-radius), min(end+radius+1, meta["frames"])):
            if not cap.grab():
                raise IOError(f)
            if f == start:
                ok, img = cap.retrieve()
                if not ok or not cv2.imwrite(str(out/f"{name}.jpg"), cv2.resize(img, (640,360))):
                    raise IOError(f)
            if f not in ball:
                continue
            xy = np.array([float(ball[f][k]) for k in ("x_px","y_px")])
            for j, (center, label) in enumerate([(start,e["from_label"]), (end,e["to_label"])]):
                box = boxes.get((f, ids[label]))
                if abs(f-center) > radius or box is None:
                    continue
                ok, img = cap.retrieve()
                if not ok:
                    raise IOError(f)
                row = dict(event=end, phase=["salida","recepcion"][j], label=label, frame=f,
                           offset=f-center, ball_x=xy[0], ball_y=xy[1], height=box[3]-box[1])
                for model, key in zip(models, ("rtm","vit")):
                    pts, scores = model(img, box)
                    for i, side in [(15,"izq"),(16,"der")]:
                        row[f"{key}_{side}_px"] = round(float(np.linalg.norm(pts[i]-xy)), 2)
                        row[f"{key}_{side}_score"] = round(float(scores[i]), 3)
                records.append(row)
                samples[j].append(row)
        counts = [len(g) for g in samples]
        title = escape(e["from_label"]+" → "+e["to_label"])
        sec = int(start/fps)
        cards.append(f"""<article data-id="{end}" data-both="{int(all(counts))}">
        <h2>{sec//60}:{sec%60:02} · {title}</h2>
        <video controls playsinline preload="none" poster="{name}.jpg" src="{name}.mp4"></video>
        <p>Salida {counts[0]} · Recepción {counts[1]} fotogramas</p>
        <button onclick="this.parentNode.querySelector('video').playbackRate=0.5">× 0,5</button>
        <button onclick="this.parentNode.querySelector('video').playbackRate=1">× 1</button>
        <select aria-label="Valoración del pase {end}"><option>Pendiente</option><option>Pase correcto</option>
        <option>Otra acción</option><option>Jugador erróneo</option><option>No se distingue</option></select></article>""")
        print(end, counts, flush=True)
    cap.release()
    if records:
        with (out/"distancias.csv").open("w") as f:
            writer = csv.DictWriter(f, fieldnames=records[0])
            writer.writeheader()
            writer.writerows(records)
    page = Path(__file__).with_name("revisar_pases.html").read_text()
    (out/"index.html").write_text(page.replace("<!--cards-->", "".join(cards)))


if __name__ == "__main__":
    main()
