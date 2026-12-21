"""SoccerNet-GSR-2025 (GPL-3.0) → dataset YOLO-pose de los 32 puntos del campo de Pizarra.

Para cada fotograma: calibración exacta imagen→campo a partir de la posición real de los jugadores (pies en la imagen
↔ bbox_pitch, RANSAC; coherencia medida ~7 cm), y proyección a la imagen de los 32 vértices del modelo de campo
(mismo orden que analytics/pipeline.PitchHomography.vertices). Visible = dentro de la imagen. Las secuencias se reparten
entre entrenamiento y validación (nunca fotogramas de una misma secuencia en las dos).

Uso: .venv/bin/python tools/gsr_a_yolo.py <carpeta con SNGS-*/ o train.zip> <salida> [--cada 10] [--val 0.15]
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analytics.pipeline import PitchHomography  # noqa: E402
from analytics.profile import from_profile  # noqa: E402

L, W = 105.0, 68.0
V = PitchHomography(0.5, pitch=from_profile({"format": "f11", "length": L, "width": W})).vertices.astype(float)
FLIP = [int(np.argmin(np.hypot(V[:, 0] - (L - x), V[:, 1] - y))) for x, y in V]   # espejo del largo (volteo horizontal)


class Src:
    """Lee secuencias de una carpeta o de un zip de GSR sin descomprimirlo entero."""
    def __init__(self, path: Path):
        self.zip = zipfile.ZipFile(path) if path.suffix == ".zip" else None
        self.path = path

    def labels(self):
        if self.zip:
            return sorted(n for n in self.zip.namelist() if n.endswith("Labels-GameState.json"))
        return sorted(str(p.relative_to(self.path)) for p in self.path.glob("*/SNGS-*/Labels-GameState.json")) + \
            sorted(str(p.relative_to(self.path)) for p in self.path.glob("SNGS-*/Labels-GameState.json"))

    def read(self, name: str) -> bytes | None:
        if self.zip:
            try:
                return self.zip.read(name)
            except KeyError:
                return None
        p = self.path / name
        return p.read_bytes() if p.exists() else None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("src", type=Path); ap.add_argument("out", type=Path)
    ap.add_argument("--cada", type=int, default=10); ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--min-vis", type=int, default=4, help="puntos visibles mínimos (con pocos también enseña a no inventar puntos)")
    a = ap.parse_args()
    src = Src(a.src)
    labs = src.labels()
    rng = np.random.default_rng(0)
    val_seqs = set(rng.choice(len(labs), max(1, int(round(a.val * len(labs)))), replace=False).tolist())
    stats = dict(train=0, val=0, sin_calibracion=0, pocos_puntos=0)
    for split in ("train", "val"):
        (a.out / "images" / split).mkdir(parents=True, exist_ok=True); (a.out / "labels" / split).mkdir(parents=True, exist_ok=True)
    for si, lab in enumerate(labs):
        split = "val" if si in val_seqs else "train"
        d = json.loads(src.read(lab))
        seq = Path(lab).parent.name; base = str(Path(lab).parent)
        by = {}
        for an in d["annotations"]:
            if an.get("supercategory") == "object" and an.get("bbox_pitch") and an["attributes"].get("role") in ("player", "goalkeeper", "referee"):
                by.setdefault(an["image_id"], []).append(an)
        for k, im in enumerate(sorted(d["images"], key=lambda x: x["file_name"])):
            if k % a.cada:
                continue
            raw = src.read(f"{base}/img1/{im['file_name']}")
            pl = by.get(im["image_id"], [])
            if raw is None or len(pl) < 6:
                continue
            feet = np.array([[p["bbox_image"]["x_center"], p["bbox_image"]["y"] + p["bbox_image"]["h"]] for p in pl], np.float32)
            true = np.array([[p["bbox_pitch"]["x_bottom_middle"] + L / 2, p["bbox_pitch"]["y_bottom_middle"] + W / 2] for p in pl], np.float32)
            Hg, inl = cv2.findHomography(feet, true, cv2.RANSAC, 0.5)
            if Hg is None or inl is None or inl.sum() < 6:
                stats["sin_calibracion"] += 1; continue
            img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            h, w = img.shape[:2]
            Hi = np.linalg.inv(Hg)
            q = np.c_[V, np.ones(len(V))] @ Hi.T
            ok = q[:, 2] > 1e-6
            xy = q[:, :2] / np.where(ok, q[:, 2], 1)[:, None]
            vis = ok & (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
            if vis.sum() < a.min_vis:
                stats["pocos_puntos"] += 1; continue
            vx, vy = xy[vis, 0], xy[vis, 1]
            x1, y1, x2, y2 = max(0, vx.min() - 20), max(0, vy.min() - 20), min(w, vx.max() + 20), min(h, vy.max() + 20)
            if (x2 - x1) < 0.3 * w or (y2 - y1) < 0.3 * h:          # pocos puntos: el campo ocupa igualmente buena parte
                cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                x1, x2 = max(0, cx - 0.3 * w), min(w, cx + 0.3 * w); y1, y2 = max(0, cy - 0.3 * h), min(h, cy + 0.3 * h)
            parts = [0, (x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h]
            for (x, y), v in zip(xy, vis):
                parts += [x / w, y / h, 2] if v else [0, 0, 0]
            name = f"{seq}_{Path(im['file_name']).stem}"
            cv2.imwrite(str(a.out / "images" / split / f"{name}.jpg"), cv2.resize(img, (960, 540)), [cv2.IMWRITE_JPEG_QUALITY, 90])
            (a.out / "labels" / split / f"{name}.txt").write_text(" ".join(f"{v:.6f}" if isinstance(v, float) else str(v) for v in parts) + "\n")
            stats[split] += 1
        print(f"{si + 1}/{len(labs)} {seq} ({split}) · {stats}", flush=True)
    (a.out / "data.yaml").write_text(f"path: {a.out.resolve()}\ntrain: images/train\nval: images/val\n"
                                     f"kpt_shape: [32, 3]\nflip_idx: {FLIP}\nnames:\n  0: pitch\n")
    print("hecho", stats)


if __name__ == "__main__":
    main()
