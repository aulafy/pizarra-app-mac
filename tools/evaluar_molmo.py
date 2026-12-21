"""Evalúa coordenadas textuales de Ollama frente al cruce de banda lejano en C07."""
import json
from pathlib import Path
import sys
import cv2
import numpy as np
from revisar_hueco_local import inspect_frame


PROMPT = ("Locate the intersection of the halfway line and the far touchline on this soccer pitch. "
          "The halfway line passes through the center circle. Return only JSON with numeric x and y "
          "in pixels from top left of this 896 by 504 image, or null if not visible.")


def main(video, controls, comparison, mode='json'):
    marks = json.loads(controls.read_text())
    rows = json.loads(comparison.read_text())
    cap = cv2.VideoCapture(str(video))
    if (cap.get(3),cap.get(4)) != (1920,1080):
        raise ValueError('Se requiere vídeo 1920 × 1080')
    errors = []
    for key,point in marks.items():
        cap.set(1,int(key))
        ok, image = cap.read()
        if not ok:
            raise OSError(key)
        if mode == 'point':
            response = inspect_frame(image, prompt="Point to the intersection of the halfway line and the far touchline on this soccer pitch.", limit=150)
            print(json.dumps(dict(frame=int(key),response=response)),flush=True)
            continue
        response = inspect_frame(image, prompt=PROMPT, limit=40)
        target = np.array(point)*2+.5
        q = np.linalg.solve(np.array(rows[key]['H']).reshape(3,3),[52.5,0,1])
        result = dict(frame=int(key),response=response,geometry_px=float(np.linalg.norm(q[:2]/q[2]-target)))
        try:
            obj = json.loads(response.strip().removeprefix("```json").removesuffix("```"))
            xy = np.array([obj['x'],obj['y']],float)
            if np.all((xy>=0)&(xy<[896,504])):
                result['ollama_px'] = float(np.linalg.norm((xy+.5)*1920/896-.5-target))
                errors.append(result['ollama_px'])
        except (ValueError,TypeError,KeyError):
            pass
        print(json.dumps(result),flush=True)
    cap.release()
    if errors:
        print(len(errors), 'válidas, mediana px',np.median(errors), file=sys.stderr)


if __name__ == '__main__':
    main(*map(Path,sys.argv[1:4]), *sys.argv[4:])
