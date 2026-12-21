"""Inspección visual local de un hueco. No genera coordenadas ni modifica el partido."""
import argparse
import base64
import json
from pathlib import Path
from urllib.request import build_opener, ProxyHandler, Request

import cv2


def inspect_frame(frame, prompt=None, limit=120):
    h, w = frame.shape[:2]
    image = cv2.resize(frame, (896, round(h*896/w)), interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode(".jpg", image)
    if not ok:
        raise ValueError("No se pudo codificar el fotograma")
    body = dict(model="molmo3:latest", stream=False, options=dict(temperature=0, num_predict=limit),
                images=[base64.b64encode(encoded).decode()],
                prompt=prompt or "Which painted soccer pitch markings are clearly visible? Describe their location and occlusion briefly. Only report visible evidence. Do not infer distances.")
    request = Request("http://127.0.0.1:11434/api/generate", json.dumps(body).encode(),
                      {"Content-Type": "application/json"})
    with build_opener(ProxyHandler({})).open(request, timeout=180) as result:
        return json.load(result)["response"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("frames", nargs="+", type=int)
    args = parser.parse_args()
    cap = cv2.VideoCapture(str(args.video))
    try:
        for index in args.frames:
            if index < 0 or not cap.set(cv2.CAP_PROP_POS_FRAMES, index):
                raise ValueError(index)
            ok, frame = cap.read()
            if not ok:
                raise ValueError(index)
            print(json.dumps(dict(frame=index, comment=inspect_frame(frame))), flush=True)
    finally:
        cap.release()
