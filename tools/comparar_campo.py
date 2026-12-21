"""Comparación aislada de dos pesos PnLCalib con el mismo detector de líneas."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import cv2
import numpy as np
import torch


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("video", "pnl", "candidate", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--samples", type=int, default=12)
    parser.add_argument("--threshold", type=float, default=0.3434)
    args = parser.parse_args()
    root = args.pnl.resolve()
    sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(root)]
    from analytics import pnlcalib
    pnlcalib.ROOT = root
    pnlcalib.KP_THRESHOLD = args.threshold
    cap = cv2.VideoCapture(str(args.video))
    fps, frames = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not fps or not 0 < args.samples <= frames:
        parser.error("Vídeo o número de muestras inválido")
    w, h = (int(cap.get(k)) for k in (3, 4))
    if abs(w / h - 16 / 9) > .01:
        parser.error("Este ensayo solo admite 16:9")
    model = pnlcalib.PnLCalib(args.device, w, h)
    paths = [args.video, root/"weights/SV_lines", root/"weights/SV_kp", args.candidate]
    result = dict(sha256=[digest(p) for p in paths], fps=fps, size=[w, h],
                  device=args.device, threshold=args.threshold, rows=[])
    for label in ("SV", "Gegen"):
        if label == "Gegen":
            model.model.load_state_dict(torch.load(args.candidate, map_location="cpu", weights_only=True))
        for i in range(args.samples):
            index = int((i + .2) * frames / args.samples)
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f"No se pudo leer {index}")
            model.cam = pnlcalib.FramebyFrameCalib(iwidth=w, iheight=h, denormalize=True)
            row = dict(model=label, frame=index, H=None)
            try:
                pose = model.calibrate(frame)
                if pose and np.isfinite(pose["H"]).all():
                    row.update(H=pose["H"].tolist(), points=pose["n_kp"], lines=pose["n_lines"])
            except (cv2.error, np.linalg.LinAlgError, ValueError) as exc:
                row["error"] = str(exc)
            row["points"] = len(getattr(model.cam, "keypoints_dict", {}))
            row["lines"] = len(getattr(model.cam, "lines_dict", {}))
            result["rows"].append(row)
            print(label, index, row["points"], row["lines"], row["H"] is not None, flush=True)
    cap.release()
    with args.output.open("x") as f:
        json.dump(result, f, allow_nan=False)


if __name__ == "__main__":
    main()
