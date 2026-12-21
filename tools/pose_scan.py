"""Extrae poses del plano entero sin usar las cajas históricas ni enviar imágenes."""
import argparse
import json
from pathlib import Path
import cv2


def scan(video, weights, output, start, duration, step, size, device, band):
    from ultralytics import YOLO
    if step < 1 or duration<=0 or start<0:
        raise ValueError("Intervalo no válido")
    model=YOLO(str(weights))
    cap=cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError(video)
    fps=cap.get(cv2.CAP_PROP_FPS)
    first=round(start*fps)
    stop=min(int(cap.get(7)), round((start+duration)*fps))
    cap.set(1,first)
    output.mkdir(exist_ok=True,parents=True)
    meta=dict(video=video.name, fps=fps, first=first, stop=stop, step=step,
              width=int(cap.get(3)), height=int(cap.get(4)), weights=weights.name, size=size)
    top,bottom=band or (0,meta["height"])
    if not 0<=top<bottom<=meta["height"]:
        raise ValueError("Franja fuera de la imagen")
    meta["band"]=[top,bottom]
    (output/'meta.json').write_text(json.dumps(meta))
    with (output/'poses.jsonl').open('w') as stream:
        for f in range(first,stop):
            if not cap.grab():
                raise IOError(f)
            if (f-first)%step:
                continue
            ok,im=cap.retrieve()
            if not ok:
                raise IOError(f)
            r=model.predict(im[top:bottom],device=device,imgsz=size,conf=.07,iou=.55,verbose=False)[0]
            detections=[]
            for b,k in zip(r.boxes.data.cpu().numpy(),r.keypoints.data.cpu().numpy()):
                b[[1,3]]+=top
                k[:,1]+=top
                detections.append(dict(box=b[:5].round(3).tolist(),pose=k.round(3).tolist()))
            print(json.dumps([f,detections]),file=stream,flush=True)
            if (f-first)%(step*30)==0:
                print(f,len(detections),flush=True)
    cap.release()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('video','weights','output'):
        p.add_argument(key,type=Path)
    p.add_argument('--start',type=float,default=78)
    p.add_argument('--duration',type=float,default=30)
    p.add_argument('--step',type=int,default=4)
    p.add_argument('--size',type=int,default=1280)
    p.add_argument('--band',nargs=2,type=int,metavar=('TOP','BOTTOM'))
    p.add_argument('--device',default='cpu')
    scan(**vars(p.parse_args()))
