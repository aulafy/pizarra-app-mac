"""Adaptador de PnLCalib (github.com/mguti97/PnLCalib, código GPL-2.0+, pesos CC BY 4.0).

Calibra la cámara de un fotograma con dos redes HRNet (puntos clave y líneas del campo) y un
afinado de puntos y líneas. Devuelve una cámara física (posición, rotación, focal) y la
homografía imagen -> campo en NUESTRAS coordenadas (origen en el córner, x a lo largo, y a lo ancho).

El código de PnLCalib vive en third_party/PnLCalib y no se modifica.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision.transforms as T
import torchvision.transforms.functional as TF
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent / "third_party" / "PnLCalib"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.cls_hrnet import get_cls_net  # noqa: E402
from model.cls_hrnet_l import get_cls_net as get_cls_net_l  # noqa: E402
from utils.utils_calib import FramebyFrameCalib  # noqa: E402
from utils.utils_heatmap import (complete_keypoints, coords_to_dict,  # noqa: E402
                                 get_keypoints_from_heatmap_batch_maxpool,
                                 get_keypoints_from_heatmap_batch_maxpool_l)

KP_THRESHOLD, LINE_THRESHOLD = 0.3434, 0.7867   # valores por defecto del repositorio


class PnLCalib:
    def __init__(self, device: str = "mps", width: int = 1920, height: int = 1080):
        self.device = device
        cfg = yaml.safe_load(open(ROOT / "config" / "hrnetv2_w48.yaml"))
        cfg_l = yaml.safe_load(open(ROOT / "config" / "hrnetv2_w48_l.yaml"))
        self.model = get_cls_net(cfg)
        self.model.load_state_dict(torch.load(ROOT / "weights" / "SV_kp", map_location="cpu", weights_only=True))
        self.model_l = get_cls_net_l(cfg_l)
        self.model_l.load_state_dict(torch.load(ROOT / "weights" / "SV_lines", map_location="cpu", weights_only=True))
        self.model.to(device).eval()
        self.model_l.to(device).eval()
        self.resize = T.Resize((540, 960))
        self.cam = FramebyFrameCalib(iwidth=width, iheight=height, denormalize=True)

    @torch.no_grad()
    def calibrate(self, frame_bgr: np.ndarray, refine: bool = True) -> dict | None:
        img = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        x = TF.to_tensor(img).float().unsqueeze(0)
        if x.shape[-1] != 960:
            x = self.resize(x)
        x = x.to(self.device)
        heat, heat_l = self.model(x), self.model_l(x)
        kp = coords_to_dict(get_keypoints_from_heatmap_batch_maxpool(heat[:, :-1].cpu()), threshold=KP_THRESHOLD)
        ln = coords_to_dict(get_keypoints_from_heatmap_batch_maxpool_l(heat_l[:, :-1].cpu()), threshold=LINE_THRESHOLD)
        kp, ln = complete_keypoints(kp[0], ln[0], w=960, h=540, normalize=True)
        self.cam.update(kp, ln)
        res = self.cam.heuristic_voting(refine_lines=refine)
        if res is None:
            return None
        c = res["cam_params"]
        K = np.array([[c["x_focal_length"], 0, c["principal_point"][0]],
                      [0, c["y_focal_length"], c["principal_point"][1]], [0, 0, 1.0]])
        R = np.array(c["rotation_matrix"])
        Cpos = np.array(c["position_meters"])
        P = K @ R @ np.c_[np.eye(3), -Cpos]                     # coordenadas centradas de PnLCalib
        # nuestras coordenadas: X = x + 52.5, Y = y + 34 (z = 0 en el césped)
        Hpi = P[:, [0, 1, 3]] @ np.array([[1, 0, -52.5], [0, 1, -34.0], [0, 0, 1]])
        H = np.linalg.inv(Hpi)
        return dict(H=H / H[2, 2], focal=float(c["x_focal_length"]), position=(Cpos + [52.5, 34.0, 0]).tolist(),
                    rotation=R.tolist(), n_kp=len(kp), n_lines=len(ln), raw=res)
