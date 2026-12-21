"""Red pequeña de re-identificación de jugadores (entrada 128x64 BGR uint8, salida 128-d normalizada). Sin pesos ajenos."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _bloque(i, o, s):
    return nn.Sequential(nn.Conv2d(i, o, 3, s, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                         nn.Conv2d(o, o, 3, 1, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class RedReid(nn.Module):
    def __init__(self, dim=128, n_ids=0):
        super().__init__()
        self.f = nn.Sequential(_bloque(3, 32, 1), nn.MaxPool2d(2), _bloque(32, 64, 1), nn.MaxPool2d(2),
                               _bloque(64, 128, 1), nn.MaxPool2d(2), _bloque(128, 256, 1))
        self.emb = nn.Sequential(nn.Linear(256 * 2, dim), nn.BatchNorm1d(dim))
        self.cls = nn.Linear(dim, n_ids, bias=False) if n_ids else None

    def forward(self, x):
        h = self.f(x)
        h = torch.cat([F.adaptive_avg_pool2d(h, 1), F.adaptive_max_pool2d(h, 1)], 1).flatten(1)
        e = self.emb(h)
        return e, (self.cls(e) if self.cls is not None else None)


def prep(crops_bgr: np.ndarray) -> torch.Tensor:
    """(n,128,64,3) uint8 BGR -> tensor normalizado"""
    x = torch.from_numpy(crops_bgr[..., ::-1].copy()).permute(0, 3, 1, 2).float() / 255
    return (x - 0.45) / 0.25


class Huella:
    """Huella de apariencia por detección para analytics/seguidor.SeguidorApariencia (models/reid_st2.pt)."""

    def __init__(self, pesos, device: str = "cpu", min_conf: float = 0.25):
        import cv2  # noqa: F401
        self.dev = device if (device != "mps" or torch.backends.mps.is_available()) and (device != "cuda" or torch.cuda.is_available()) else "cpu"
        self.net = RedReid(); self.net.load_state_dict(torch.load(str(pesos), map_location="cpu", weights_only=True))
        self.net.to(self.dev).eval(); self.min_conf = min_conf

    @torch.no_grad()
    def __call__(self, frame: np.ndarray, xyxy: np.ndarray, conf: np.ndarray) -> np.ndarray:
        import cv2
        out = np.full((len(xyxy), 128), 1 / np.sqrt(128), np.float32)
        idx = np.where(conf >= self.min_conf)[0]
        if not len(idx):
            return out
        cs = []
        for i in idx:
            x1, y1, x2, y2 = [int(v) for v in xyxy[i]]
            c = frame[max(0, y1):max(y1 + 1, y2), max(0, x1):max(x1 + 1, x2)]
            cs.append(cv2.resize(c, (64, 128)) if c.size else np.zeros((128, 64, 3), np.uint8))
        out[idx] = F.normalize(self.net(prep(np.stack(cs)).to(self.dev))[0], dim=1).cpu().numpy()
        return out
