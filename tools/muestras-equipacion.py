"""Recortes RGB para evaluar el descriptor del visor con anotaciones MOT de SoccerTrack."""
import json
import sys
from pathlib import Path
import cv2

def extract(file, out):
    frames = {}
    for line in file.read_text().splitlines():
        f, _, x, y, w, h = map(lambda v: int(float(v)+.5), line.split(',')[:6])
        if f % 125 in (8, 33, 58):
            frames.setdefault(f, []).append((x, y, w, h))
    video = cv2.VideoCapture(str(file.parent / 'clips' / (file.stem + '.mp4')))
    samples = {}
    try:
        for i in range(max(frames)+1):
            if not video.grab():
                raise RuntimeError(f'Falta imagen {i}')
            if i not in frames:
                continue
            ok, image = video.retrieve()
            if not ok:
                raise RuntimeError(i)
            samples[i] = {}
            for x, y, w, h in frames[i]:
                crop = image[max(0,y):y+h,max(0,x):x+w]
                key = f'{x},{y},{x+w},{y+h}'
                if crop.size and w>=8 and h>=24:
                    samples[i][key] = cv2.resize(crop,(8,12), interpolation=cv2.INTER_AREA)[:,:,::-1].flatten().tolist()
    finally:
        video.release()
    (out / (file.stem+'.json')).write_text(json.dumps(samples))
    print(file.stem,len(samples),flush=True)

if __name__ == '__main__':
    for name in sys.argv[2:]:
        extract(Path(name),Path(sys.argv[1]))
