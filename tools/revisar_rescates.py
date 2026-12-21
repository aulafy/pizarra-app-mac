"""Genera pistas visuales de los candidatos adicionales sin alterar las marcas ciegas."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base",type=Path)
    parser.add_argument("banco",type=Path)
    args = parser.parse_args()
    samples = json.loads((args.banco/"rescate.json").read_text())
    folder = args.banco/"secuencias"
    folder.mkdir(exist_ok=True)
    cap, last = None, None
    tiles = []
    proposals = []
    for sample in samples:
        if sample["historico"] is not None or not sample["rescate"]:
            continue
        mid = sample["partido"]
        if mid != last:
            if cap is not None:
                cap.release()
            cap = cv2.VideoCapture(str(args.base/"uploads"/(mid+".mp4")))
            last = mid
        proposals.append(sample)
        x,y = map(round,sample["rescate"])
        f = sample["frame"]
        cap.set(cv2.CAP_PROP_POS_FRAMES,f-4)
        strip = []
        for off in range(-4,5):
            if not cap.grab() or round(cap.get(1)) != f+off+1:
                raise IOError((mid,f))
            if off not in (-4,0,4):
                continue
            ok,img = cap.retrieve()
            if not ok:
                raise IOError((mid,f))
            crop = cv2.warpAffine(img,np.float32([[1,0,100-x],[0,1,80-y]]),(200,160))
            if off==0:
                tile = crop[30:130,40:160].copy()
                cv2.putText(tile,str(len(tiles)+1),(3,16),0,.5,(0,255,255),1,cv2.LINE_AA)
                tiles.append(tile)
            strip.append(cv2.resize(crop,(400,320)))
        if not cv2.imwrite(str(folder/(sample["id"]+".jpg")),np.hstack(strip)):
            raise IOError(sample["id"])
    if cap is not None:
        cap.release()
    template = Path(__file__).with_suffix(".html").read_text()
    (folder/"index.html").write_text(template.replace("/*DATA*/",json.dumps(proposals).replace("<","\\u003c")))
    if tiles:
        tiles.extend([np.zeros_like(tiles[0])]*((-len(tiles))%8))
        cv2.imwrite(str(folder/"resumen.jpg"),np.vstack([np.hstack(tiles[i:i+8]) for i in range(0,len(tiles),8)]))


if __name__=="__main__":
    main()
