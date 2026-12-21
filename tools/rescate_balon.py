"""Segunda pasada experimental en muestras sin balón histórico. Solo propone revisiones."""
import argparse
import json
import math
from pathlib import Path


def compatible(p, before, after):
    # Exigir continuidad a ambos lados, movimiento y trayectoria local casi lineal.
    x, y, _ = p
    for a, b, _ in before:
        if math.hypot(x-a, y-b) > 48:
            continue
        for c, d, _ in after:
            if (math.hypot(c-x, d-y) <= 48 and math.hypot(c-a, d-b) >= 3
                    and math.hypot((a+c)/2-x, (b+d)/2-y) <= 6):
                return True
    return False


def candidatos(model, img):
    h, w = img.shape[:2]
    side = min(800, w, h)
    out = []
    step = max(1,int(side*.8))
    xs = list(range(0,w-side,step))+[w-side]
    ys = list(range(0,h-side,step))+[h-side]
    for x in xs:
        for y in ys:
            result = model(img[y:y+side,x:x+side], imgsz=1024, conf=.1,
                           classes=[0],verbose=False)[0]
            if result.names[0] != "ball":
                raise ValueError("Modelo incompatible")
            for box, score in zip(result.boxes.xywh.tolist(),result.boxes.conf.tolist()):
                u,v,bw,bh = box
                if max(bw,bh) <= 45 and min(bw,bh) >= 2:
                    out.append([x+u,y+v,score])
    return out


def main():
    import cv2
    from ultralytics import YOLO
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("base",type=Path)
    ap.add_argument("banco",type=Path)
    ap.add_argument("modelo",type=Path)
    args = ap.parse_args()
    model = YOLO(str(args.modelo),task="detect")
    cap, last = None, None
    samples = json.loads((args.banco/"muestras.json").read_text())
    for s in samples:
        s["rescate"] = s["historico"]
        if s["historico"] is not None:
            continue
        if s["partido"] != last:
            if cap is not None:
                cap.release()
            last = s["partido"]
            print(last,flush=True)
            cap = cv2.VideoCapture(str(args.base/"uploads"/(last+".mp4")))
        cap.set(cv2.CAP_PROP_POS_FRAMES,s["frame"]-1)
        seq = []
        for f in range(s["frame"]-1,s["frame"]+2):
            ok, image = cap.read()
            if not ok or round(cap.get(1)) != f+1:
                raise IOError((last,f))
            seq.append(candidatos(model,image))
        options = [p for p in seq[1] if compatible(p,seq[0],seq[2])]
        s["candidatos"] = len(seq[1])
        if options:
            best = max(options,key=lambda p:p[2])
            s["rescate"] = best[:2]
            s["conf_rescate"] = best[2]
    if cap is not None:
        cap.release()
    (args.banco/"rescate.json").write_text(json.dumps(samples,indent=1))


if __name__ == "__main__":
    main()
