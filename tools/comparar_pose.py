"""Compara tobillos en cajas reales de Pizarra sin modificar el análisis."""
import argparse
import csv
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analytics.movimiento import pose2d


def muestra(path, n):
    grupos = [[], [], []]
    with path.open() as f:
        for r in csv.DictReader(f):
            if int(r["cls"]) != 2 or float(r["conf"]) < .6:
                continue
            box = np.array([float(r[k]) for k in ("x1", "y1", "x2", "y2")])
            h = box[3] - box[1]
            if h > 0 and box[2] > box[0]:
                grupos[int(h >= 50) + int(h >= 75)].append((int(r["frame"]), r["track_id"], box))
    for grupo in grupos:
        if grupo:
            for i in np.linspace(0, len(grupo)-1, min(n, len(grupo)), dtype=int):
                yield grupo[i]


def vitpose(path):
    import torch
    from transformers import VitPoseImageProcessorPil, VitPoseForPoseEstimation
    torch.set_num_threads(4)
    proc = VitPoseImageProcessorPil.from_pretrained(path, local_files_only=True)
    model = VitPoseForPoseEstimation.from_pretrained(path, local_files_only=True, use_safetensors=True).eval()

    @torch.inference_mode()
    def infer(img, box):
        x, y, x2, y2 = box
        boxes = [[[x, y, x2-x, y2-y]]]
        inputs = proc(images=cv2.cvtColor(img, cv2.COLOR_BGR2RGB), boxes=boxes, return_tensors="pt")
        out = model(**inputs, dataset_index=torch.zeros(1, dtype=torch.long))
        pose = proc.post_process_pose_estimation(out, boxes=boxes)[0][0]
        return np.asarray(pose["keypoints"]), np.asarray(pose["scores"]).reshape(-1)
    return infer


def panel(img, box, poses, title):
    x, y, x2, y2 = box
    scale = 165 / (y2-y)
    offset = np.array([72, 112]) - scale * np.array([(x+x2)/2, (y+y2)/2])
    crop = cv2.warpAffine(img, np.c_[scale*np.eye(2), offset], (144, 224))
    tiles = []
    for label, pts, color in zip([title, "RTMPose", "ViTPose++"], [None, *poses],
                                  [(230,230,230), (30,240,255), (255,245,80)]):
        tile = crop.copy()
        if pts is not None:
            p = np.rint(pts*scale + offset).astype(int)
            for i, j in pose2d.ARISTAS:
                if max(i,j) < 17:
                    cv2.line(tile, p[i], p[j], color, 1, cv2.LINE_AA)
            for k in [15,16]:
                cv2.circle(tile, p[k], 4, color, 2)
        tile[:22] = (32,26,19)
        cv2.putText(tile, label, (6,16), cv2.FONT_HERSHEY_SIMPLEX, .43, color, 1, cv2.LINE_AA)
        tiles.append(tile)
    return np.hstack(tiles)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("partido", "video", "modelo", "salida"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--rtm", type=Path, default=pose2d.POSE_ONNX)
    ap.add_argument("--n", type=int, default=8, help="muestras por rango de altura")
    a = ap.parse_args()
    meta = json.loads((a.partido/"meta.json").read_text())
    cap = cv2.VideoCapture(str(a.video))
    if (cap.get(3), cap.get(4)) != (meta["width"], meta["height"]) or abs(cap.get(5)-meta["fps"]) > .1:
        ap.error("El vídeo no coincide con la resolución o frecuencia del análisis")
    pose2d.POSE_ONNX = a.rtm
    models = [pose2d.EstimadorPose(False), vitpose(a.modelo)]
    rows, panels, worst = [], {}, {}
    for frame, track, box in muestra(a.partido/"detections.csv", a.n):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
        ok, img = cap.read()
        if not ok:
            raise ValueError(f"No se pudo leer el fotograma {frame}")
        h = box[3]-box[1]
        row = dict(frame=frame, track=track, height_px=round(h, 1))
        poses = []
        for name, infer in zip(("rtm", "vit"), models):
            start = time.perf_counter()
            pts, scores = infer(img, box)
            row[name+"_ms"] = round(1000*(time.perf_counter()-start), 2)
            poses.append(pts[:17])
            for i, side in [(15, "izq"), (16, "der")]:
                for key, val in zip(("x", "y", "score"), [*pts[i], scores[i]]):
                    row[f"{name}_{side}_{key}"] = round(float(val), 3)
        row["delta_px"] = round(float(np.linalg.norm(poses[0][15:17]-poses[1][15:17], axis=1).mean()), 2)
        # Diagnóstico de lateralidad. No reasignar pies en los datos originales.
        swapped = np.linalg.norm(poses[0][15:17]-poses[1][[16, 15]], axis=1).mean()
        row["delta_cruzado_px"] = round(float(swapped), 2)
        rows.append(row)
        band = int(h >= 50)+int(h >= 75)
        if band not in worst or row["delta_px"] > worst[band][0]:
            worst[band] = (row["delta_px"], panel(img, box, poses, f"F{frame} / {h:.0f} px"))
        if band not in panels:
            panels[band] = panel(img, box, poses, f"F{frame} / {h:.0f} px")
    cap.release()
    if not rows:
        ap.error("Sin jugadores para comparar")
    a.salida.mkdir(parents=True, exist_ok=True)
    with (a.salida/"tobillos.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    if not cv2.imwrite(str(a.salida/"comparacion.png"), np.vstack(list(panels.values()))):
        raise IOError("Error al guardar la comparación")
    if not cv2.imwrite(str(a.salida/"discrepancias.png"), np.vstack([v[1] for v in worst.values()])):
        raise IOError("Error al guardar las discrepancias")
    print(len(rows), "cajas. Medianas (primera caja excluida del tiempo)")
    for k in ("delta_px", "rtm_ms", "vit_ms"):
        vals = [r[k] for r in rows[int(k.endswith("_ms")):]]
        print(k, np.median(vals) if vals else "sin muestra")


if __name__ == "__main__":
    main()
