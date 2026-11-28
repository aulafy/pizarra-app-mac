"""Pista para las «correcciones de 1 minuto»: ¿se parecen los dos recortes? (huella SigLIP + color de la ropa).

Para cada pareja (recuadro A al final de su tramo, recuadro B al principio del otro) devuelve una nota de 0 a 1 de que
sean el mismo jugador. Con ella la app ordena las parejas (primero las más claras) y enseña «Pizarra cree que sí / no
está segura». Medido en tests/eval_reid_fusion.py: SigLIP sola AUC 0,84–0,88, combinada con el color 0,87–0,91 (Qwen3-VL
como juez, en cambio, azar). La nota es una pista: decide el entrenador.
"""
from __future__ import annotations

import math
import threading
from pathlib import Path

import cv2
import numpy as np

_LOCK = threading.Lock()
_MODEL = None


def _model():
    global _MODEL
    with _LOCK:
        if _MODEL is None:
            import torch
            from transformers import AutoProcessor, SiglipVisionModel
            from analytics.pipeline import SIGLIP_LOCAL
            name = str(SIGLIP_LOCAL) if SIGLIP_LOCAL.exists() else "google/siglip-base-patch16-224"
            dev = "mps" if torch.backends.mps.is_available() else "cpu"
            _MODEL = (SiglipVisionModel.from_pretrained(name).to(dev).eval(), AutoProcessor.from_pretrained(name), dev)
    return _MODEL


def _hist(c):
    hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1], None, [12, 6], [0, 180, 0, 256]).ravel()
    return h / (h.sum() + 1e-9)


def scores(video: Path, pairs: list[dict]) -> list[float | None]:
    """pairs: [{"a": [f, x1, y1, x2, y2], "b": [f, x1, y1, x2, y2]}] → nota 0..1 (None si no se pudo recortar)."""
    import torch
    model, proc, dev = _model()
    cap = cv2.VideoCapture(str(video))
    crops, hists = {}, {}
    for i, p in enumerate(pairs):
        for side in ("a", "b"):
            ref = p.get(side)
            if not ref:
                continue
            f, x1, y1, x2, y2 = (int(v) for v in ref)
            cap.set(cv2.CAP_PROP_POS_FRAMES, f); ok, img = cap.read()
            if not ok:
                continue
            c = img[max(0, y1):y2, max(0, x1):max(x1 + 4, x2)]
            if c.size < 64:
                continue
            H = c.shape[0]
            crops[(i, side)] = cv2.cvtColor(c[: max(8, int(H * .75))], cv2.COLOR_BGR2RGB)
            hists[(i, side)] = np.r_[_hist(c[int(H * .2):int(H * .5)]), _hist(c[int(H * .5):int(H * .95)])]
    cap.release()
    keys = list(crops)
    emb = {}
    with torch.no_grad():
        for j in range(0, len(keys), 32):
            ks = keys[j:j + 32]
            e = model(**proc(images=[crops[k] for k in ks], return_tensors="pt").to(dev)).pooler_output
            for k, v in zip(ks, torch.nn.functional.normalize(e, dim=1).cpu().numpy()):
                emb[k] = v
    out = []
    for i in range(len(pairs)):
        if (i, "a") not in emb or (i, "b") not in emb:
            out.append(None); continue
        sig = float(np.dot(emb[(i, "a")], emb[(i, "b")]))
        col = float(np.sum(np.sqrt(hists[(i, "a")] * hists[(i, "b")])))
        z = 38.0 * (sig - 0.944) + 6.0 * (col - 0.8)       # pesos de eval_reid_fusion (centrados en el punto dudoso)
        out.append(round(1.0 / (1.0 + math.exp(-z)), 3))
    return out
