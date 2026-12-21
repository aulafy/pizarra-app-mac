"""Recortes de jugadores con identidad de SoccerTrack v2 (CC BY 4.0) para entrenar re-identificación.
Clips de entrenamiento: todos menos los de prueba (118578, 132877) y validación (128058, que va a val/).
Un recorte cada --cada fotogramas por jugador, 128x64, en <salida>/{train,val}/<clip>_<id>/<frame>.jpg
Uso: python tools/st2_reid_recortes.py --salida output/st2_reid [--cada 25]
"""
import argparse
from pathlib import Path
import cv2, numpy as np
ROOT = Path(__file__).resolve().parents[1]; D = ROOT / "datasets" / "soccertrack-v2" / "mot"
PRUEBA = {"118578", "132877"}; VAL = {"128058"}

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--salida", default="output/st2_reid"); ap.add_argument("--cada", type=int, default=25)
    a = ap.parse_args(); sal = ROOT / a.salida
    for txt in sorted(D.glob("*.txt")):
        clip = txt.stem
        if clip in PRUEBA:
            continue
        parte = "val" if clip in VAL else "train"
        g = np.loadtxt(txt, delimiter=",", usecols=range(6)); g = g[g[:, 0] % a.cada == 0]
        por = {}
        for r in g:
            por.setdefault(int(r[0]), []).append(r)
        cap = cv2.VideoCapture(str(D / "clips" / f"{clip}.mp4")); f = -1; n = 0
        while True:
            ok = cap.grab(); f += 1
            if not ok:
                break
            if f not in por:
                continue
            _, im = cap.retrieve()
            for r in por[f]:
                x, y, w, h = [int(v) for v in r[2:6]]
                c = im[max(0, y):y + h, max(0, x):x + w]
                if c.size == 0 or h < 16:
                    continue
                d = sal / parte / f"{clip}_{int(r[1])}"; d.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(d / f"{f}.jpg"), cv2.resize(c, (64, 128)), [cv2.IMWRITE_JPEG_QUALITY, 90]); n += 1
        print(clip, parte, n, flush=True)

if __name__ == "__main__":
    main()
