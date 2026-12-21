"""Huella de analytics/reid_red (models/reid_st2.pt) para cada detección guardada -> <clip>_reid.npy
Uso: python tests/rasgos_reid.py 132877 [--pesos models/reid_st2.pt] [--min-conf 0.25]
"""
import argparse, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests"))
from barrido_seguimiento import D  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("clip"); ap.add_argument("--pesos", default="models/reid_st2.pt")
    ap.add_argument("--min-conf", type=float, default=0.25); a = ap.parse_args()
    import cv2, torch, torch.nn.functional as F
    from analytics.reid_red import RedReid, prep
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    net = RedReid(); net.load_state_dict(torch.load(ROOT / a.pesos, map_location="cpu", weights_only=True)); net.to(dev).eval()
    d = np.load(ROOT / "output" / f"{a.clip}_det.npz")["d"]; out = np.full((len(d), 128), 1 / np.sqrt(128), np.float32)
    idx = defaultdict(list)
    for i, r in enumerate(d):
        if r[5] >= a.min_conf:
            idx[int(r[0])].append(i)
    cap = cv2.VideoCapture(str(D / "clips" / f"{a.clip}.mp4"))
    for f in range(int(d[:, 0].max()) + 1):
        ok, im = cap.read()
        if not ok:
            break
        ii = idx.get(f, []); cs = []
        for i in ii:
            x1, y1, x2, y2 = [int(v) for v in d[i, 1:5]]; c = im[max(0, y1):max(y1 + 1, y2), max(0, x1):max(x1 + 1, x2)]
            cs.append(cv2.resize(c, (64, 128)) if c.size else np.zeros((128, 64, 3), np.uint8))
        if cs:
            with torch.no_grad():
                out[ii] = F.normalize(net(prep(np.stack(cs)).to(dev))[0], dim=1).cpu().numpy()
    np.save(ROOT / "output" / f"{a.clip}_reid.npy", out)


if __name__ == "__main__":
    main()
