"""Segunda opinión para el balón en los huecos: WASB (BMVC 2023, NTT, código MIT, analytics/wasb_hrnet.py).

Examen SoccerTrack (tests/eval_ball_wasb.py): solo encuentra 6/32 balones frente a 11/32 del detector actual, pero 4
de los suyos son balones que el actual no ve → juntos 15/32 sin errores. Es lento, así que solo se usa donde el
detector no encuentra nada, mirando la ventana alrededor de la posición prevista en 3 fotogramas seguidos.

Los pesos del modelo de fútbol (wasb_soccer_best.pth.tar, entrenado con el conjunto de datos ISSIA) NO se distribuyen
con Pizarra hasta confirmar la licencia de ISSIA: solo se usan si están en models/. Se cargan con
torch.load(weights_only=True) (solo tensores).
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "models" / "wasb_soccer_best.pth.tar"
TILE_H = 360                       # alto de la ventana (px de vídeo): la escala que mejor funcionó en el examen
MEAN = np.array([0.485, 0.456, 0.406]); STD = np.array([0.229, 0.224, 0.225])


class _AD(dict):
    def __getattr__(self, k):
        return self[k]


def _ad(x):
    return _AD({k: _ad(v) for k, v in x.items()}) if isinstance(x, dict) else [_ad(v) for v in x] if isinstance(x, list) else x


class WasbBall:
    def __init__(self, weights: Path = WEIGHTS):
        import torch
        import yaml
        from analytics.wasb_hrnet import HRNet
        cfg = _ad(yaml.safe_load((ROOT / "analytics" / "wasb_config.yaml").read_text()))
        self.model = HRNet(cfg)
        sd = torch.load(weights, map_location="cpu", weights_only=True)
        sd = sd.get("model_state_dict", sd.get("state_dict", sd))
        self.model.load_state_dict({k.replace("module.", ""): v for k, v in sd.items()})
        self.dev = "mps" if torch.backends.mps.is_available() else "cpu"
        self.model = self.model.to(self.dev).eval()
        self.torch = torch

    @staticmethod
    def available() -> bool:
        return WEIGHTS.exists()

    def find(self, frames: list[np.ndarray], px: float, py: float) -> tuple[float, float, float] | None:
        """frames = [t-2, t-1, t] (BGR, mismo tamaño). Busca el balón del fotograma t en la ventana 16:9 centrada en
        (px, py). Devuelve (x, y, puntuación) en píxeles del vídeo, o None."""
        H, W = frames[-1].shape[:2]
        th = min(TILE_H, H); tw = min(int(th * 16 / 9), W)
        x0 = int(np.clip(px - tw / 2, 0, W - tw)); y0 = int(np.clip(py - th / 2, 0, H - th))

        def prep(im):
            x = cv2.resize(im[y0:y0 + th, x0:x0 + tw], (512, 288))[:, :, ::-1] / 255.0
            return ((x - MEAN) / STD).transpose(2, 0, 1)
        inp = np.concatenate([prep(f) for f in frames], axis=0)[None]
        with self.torch.no_grad():
            out = self.model(self.torch.tensor(inp, dtype=self.torch.float32, device=self.dev))
        hm = self.torch.sigmoid(out[0][0, -1]).cpu().numpy()
        yy, xx = np.unravel_index(int(np.argmax(hm)), hm.shape)
        return x0 + (xx + 0.5) * tw / 512, y0 + (yy + 0.5) * th / 288, float(hm[yy, xx])
