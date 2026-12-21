"""Evalúa lecturas locales en el candidato y sus muestras, sin enviar la etiqueta al modelo."""
import argparse
import json
from pathlib import Path
import cv2
from jersey_ocr import ask

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("analysis", type=Path)
    parser.add_argument("cases", type=Path, help="JSON de casos con track, frames y number")
    parser.add_argument("--model", default="molmo3:latest")
    args = parser.parse_args()
    if "cloud" in args.model.lower():
        parser.error("Se requiere un modelo local")
    boxes = json.loads(args.analysis.read_text())["boxes"]
    cap = cv2.VideoCapture(str(args.analysis.with_suffix(".mp4")))
    try:
        for case in json.loads(args.cases.read_text()):
            for frame in case["frames"]:
                matches = [b for b in boxes[frame] if b[0] == case["track"]]
                if len(matches) != 1:
                    raise ValueError(f"Detección ambigua en {frame}")
                x,y,u,v = map(int,matches[0][1:5])
                cap.set(cv2.CAP_PROP_POS_FRAMES,frame)
                ok,image = cap.read()
                if not ok:
                    raise ValueError(frame)
                torso = image[max(0,y):y+int((v-y)*.62),max(0,x-4):u+4]
                scale = max(1.,600/torso.shape[0])
                crop = cv2.resize(torso,None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC)
                number = ask(args.model,crop)
                print(json.dumps(dict(frame=frame,expected=case["number"],read=number,
                                      model=args.model)),flush=True)
    finally:
        cap.release()

if __name__ == "__main__":
    main()
