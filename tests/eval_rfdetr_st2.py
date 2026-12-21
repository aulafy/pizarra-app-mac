"""Examen del RF-DETR afinado (tools/entrenar_rfdetr.py) en SoccerTrack v2, igual que tests/eval_st2_deteccion.py:
recall a IoU ≥ 0,5 (húngaro) por clip y por alto, y cajas sobrantes. Mosaico de --tile px con 20 % de solape y NMS.
Uso: python tests/eval_rfdetr_st2.py --pesos checkpoint_best_total.pth --clips 118578,132877 [--cada 100] [--conf 0.3]
"""
import argparse, json, sys
from collections import defaultdict
from pathlib import Path
import cv2, numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "tests"))
from eval_st2_deteccion import ALTOS, D, emparejar, gt_por_frame  # noqa: E402


def offs(n, t, s):
    o = list(range(0, max(1, n - t + 1), s)); last = max(0, n - t)
    return o if o[-1] == last else o + [last]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--pesos", required=True); ap.add_argument("--clips", default="118578,132877")
    ap.add_argument("--cada", type=int, default=100); ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--tile", type=int, default=704); ap.add_argument("--json")
    a = ap.parse_args()
    import torch, torchvision
    from PIL import Image
    from rfdetr import RFDETRMedium
    m = RFDETRMedium(pretrain_weights=a.pesos, resolution=a.tile)
    tot = defaultdict(lambda: [0, 0]); res = {}; sob_t = nfr = 0
    for c in a.clips.split(","):
        gt = gt_por_frame(D / f"{c}.txt"); cap = cv2.VideoCapture(str(D / "clips" / f"{c}.mp4")); ok_c = n_c = sob_c = 0
        for f in range(0, max(gt) + 1, a.cada):
            cap.set(cv2.CAP_PROP_POS_FRAMES, f); ok, im = cap.read()
            if not ok or f not in gt:
                continue
            H, W = im.shape[:2]; st = int(a.tile * 0.8); B, S = [], []
            tiles, org = [], []
            for y0 in offs(H, a.tile, st):
                for x0 in offs(W, a.tile, st):
                    tiles.append(Image.fromarray(cv2.cvtColor(im[y0:y0 + a.tile, x0:x0 + a.tile], cv2.COLOR_BGR2RGB))); org.append((x0, y0))
            outs = m.predict(tiles, threshold=a.conf)
            outs = outs if isinstance(outs, list) else [outs]
            for d, (x0, y0) in zip(outs, org):
                if len(d):
                    B.append(d.xyxy + [x0, y0, x0, y0]); S.append(d.confidence)
            if B:
                B = np.concatenate(B); S = np.concatenate(S)
                k = torchvision.ops.nms(torch.tensor(B, dtype=torch.float32), torch.tensor(S, dtype=torch.float32), 0.5).numpy()
                B = B[k]
            else:
                B = np.zeros((0, 4))
            g = gt[f]; mk = emparejar(g, B); hs = g[:, 3] - g[:, 1]
            for lo, hi in ALTOS:
                q = (hs >= lo) & (hs < hi); tot[(lo, hi)][0] += int(mk[q].sum()); tot[(lo, hi)][1] += int(q.sum())
            ok_c += int(mk.sum()); n_c += len(g); sob_c += max(0, len(B) - int(mk.sum())); nfr += 1
        sob_t += sob_c; res[c] = dict(recall=round(ok_c / max(n_c, 1), 3), sobrantes=sob_c)
        print(f"{c}: recall {100 * ok_c / max(n_c, 1):.1f} % ({ok_c}/{n_c}), cajas sobrantes {sob_c}", flush=True)
    r = sum(v[0] for v in tot.values()) / max(1, sum(v[1] for v in tot.values()))
    pa = {f"{lo}-{hi if hi < 10_000 else ''}px": f"{100 * v[0] / max(v[1], 1):.1f} % de {v[1]}" for (lo, hi), v in tot.items()}
    print(f"TOTAL RF-DETR ({nfr} fotogramas): recall {100 * r:.1f} %, sobrantes {sob_t / max(nfr, 1):.2f}/fotograma"); print("  por alto:", pa)
    if a.json:
        Path(a.json).write_text(json.dumps(dict(recall=r, por_alto=pa, clips=res), indent=1))


if __name__ == "__main__":
    main()
