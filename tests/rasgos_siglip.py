"""Huella SigLIP (cuerpo entero) de cada detección guardada por tests/barrido_seguimiento.py detectar -> <clip>_siglip.npy
Detecciones con confianza < --min-conf llevan un vector uniforme (la primera asociación solo usa las de confianza alta).
Uso: python tests/rasgos_siglip.py 132877 [--min-conf 0.25]
"""
import argparse, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests"))
from barrido_seguimiento import D  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("clip"); ap.add_argument("--min-conf", type=float, default=0.25)
    a = ap.parse_args()
    import cv2, torch
    from transformers import AutoProcessor, SiglipVisionModel
    name = "google/siglip-base-patch16-224"
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    model = SiglipVisionModel.from_pretrained(name).to(dev).eval(); proc = AutoProcessor.from_pretrained(name)
    d = np.load(ROOT / "output" / f"{a.clip}_det.npz")["d"]
    out = np.full((len(d), 768), 1 / np.sqrt(768), np.float32)
    idx = defaultdict(list)
    for i, r in enumerate(d):
        if r[5] >= a.min_conf:
            idx[int(r[0])].append(i)
    cap = cv2.VideoCapture(str(D / "clips" / f"{a.clip}.mp4")); crops, own = [], []; t0 = time.time()

    def flush():
        if not crops:
            return
        with torch.no_grad():
            e = model(**proc(images=crops, return_tensors="pt").to(dev)).pooler_output
            out[own] = torch.nn.functional.normalize(e, dim=1).cpu().numpy()
        crops.clear(); own.clear()
    for f in range(int(d[:, 0].max()) + 1):
        ok, im = cap.read()
        if not ok:
            break
        for i in idx.get(f, []):
            x1, y1, x2, y2 = [int(v) for v in d[i, 1:5]]
            c = im[max(0, y1):y2, max(0, x1):x2]
            if c.size:
                crops.append(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)); own.append(i)
        if len(crops) >= 128:
            flush()
        if f % 500 == 0:
            print(a.clip, f, round(time.time() - t0), flush=True)
    flush()
    np.save(ROOT / "output" / f"{a.clip}_siglip.npy", out)


if __name__ == "__main__":
    main()
