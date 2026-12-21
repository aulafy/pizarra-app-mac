"""Contrasta el eje X=52.5 del campo con marcas manuales en píxeles de un vídeo 105x68."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np


def projected_x(matrix, y):
    H = np.asarray(matrix, dtype=float).reshape(3, 3)
    a, b, c = H[0] - 52.5 * H[2]
    if abs(a) < 1e-10:
        return None
    return -(b * y + c) / a


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("video", "reference", "trial", "marks", "out"):
        parser.add_argument(name, type=Path)
    p = parser.parse_args()
    homs = json.loads(p.reference.read_text())["homs"]
    trial = json.loads(p.trial.read_text())
    marks = json.loads(p.marks.read_text())
    cap = cv2.VideoCapture(str(p.video))
    colors = [(0, 170, 255), (255, 195, 40), (230, 80, 255)]
    panels = []
    for frame, x, y in marks:
        cap.set(1, frame)
        ok, image = cap.read()
        if not ok or list(image.shape[1::-1]) != trial["size"]:
            raise ValueError("Vídeo incompatible")
        matrices = {"Previo": homs["H"][frame // homs["step"]] if frame % homs["step"] == 0 else None}
        matrices.update({r["model"]: r["H"] for r in trial["rows"] if r["frame"] == frame})
        panel = cv2.resize(image, (640, 360))
        panel = cv2.copyMakeBorder(panel, 0, 80, 0, 0, cv2.BORDER_CONSTANT, value=(30, 26, 22))
        scale = 640 / image.shape[1]
        seconds = int(frame / trial["fps"])
        cv2.putText(panel, f"{seconds//60:02}:{seconds%60:02}", (16, 34), 0, .8, (255,255,255), 2)
        for i, (name, H) in enumerate(matrices.items()):
            pred = projected_x(H, y) if H is not None else None
            label = "sin dato"
            if pred is not None:
                label = f"{abs(pred-x):.1f} px"
                for j in range(90, 355, 14):
                    pts = [(round(np.clip(projected_x(H, k/scale)*scale, -5000, 5000)), k) for k in (j, j+7)]
                    cv2.line(panel, *pts, colors[i], 2, cv2.LINE_AA)
            print(frame, name, label)
            cv2.putText(panel, name+" "+label, (12+210*i, 394), 0, .58, colors[i], 1, cv2.LINE_AA)
        cv2.circle(panel, (round(x*scale), round(y*scale)), 6, (80,255,130), 2)
        cv2.putText(panel, "Verde: marca manual   |   Error horizontal en el original", (12,424),0,.53,(80,255,130),1,cv2.LINE_AA)
        panels.append(panel)
    cap.release()
    if not cv2.imwrite(str(p.out), np.vstack(panels)):
        raise OSError(p.out)


if __name__ == "__main__":
    main()
