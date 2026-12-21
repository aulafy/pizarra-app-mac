"""Segmentador propio de líneas del campo (U-Net pequeña en PyTorch, BSD). Entrenado con el juego gemelo, que da las
máscaras exactas; aumentos de color para césped seco/artificial, desenfoque, ruido y compresión JPEG (vídeo amateur).

Entrenar:  .venv/bin/python -I -m analytics.segmentador_lineas entrenar /Volumes/pizarra/datasets/lineas_gemelo modelo.pt
Predecir:  mask = SegmentadorLineas("modelo.pt").mascara(img_bgr)   # uint8 0/255 al tamaño de la imagen
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

TAM = (480, 272)          # ancho, alto de trabajo (múltiplo de 16)


def _bloque(a, b):
    return nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(inplace=True),
                         nn.Conv2d(b, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, c=(16, 32, 64, 128)):
        super().__init__()
        self.e = nn.ModuleList([_bloque(3, c[0]), _bloque(c[0], c[1]), _bloque(c[1], c[2]), _bloque(c[2], c[3])])
        self.u = nn.ModuleList([nn.ConvTranspose2d(c[i + 1], c[i], 2, stride=2) for i in range(3)])
        self.d = nn.ModuleList([_bloque(2 * c[i], c[i]) for i in range(3)])
        self.out = nn.Conv2d(c[0], 1, 1)

    def forward(self, x):
        s = []
        for i, b in enumerate(self.e):
            x = b(x)
            if i < 3: s.append(x); x = F.max_pool2d(x, 2)
        for i in (2, 1, 0):
            x = self.d[i](torch.cat([self.u[i](x), s[i]], 1))
        return self.out(x)


def _aumentar(img, m):
    if random.random() < 0.5: img, m = img[:, ::-1], m[:, ::-1]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 0] = (hsv[..., 0] + random.uniform(-14, 6)) % 180            # hacia amarillo (césped seco)
    hsv[..., 1] *= random.uniform(0.45, 1.2); hsv[..., 2] *= random.uniform(0.6, 1.3)
    img = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)
    if random.random() < 0.5:                                              # líneas gastadas: bajar su contraste
        k = random.uniform(0.3, 0.9); blur = cv2.GaussianBlur(img, (0, 0), 3)
        img = np.where(m[..., None] > 0, (img * k + blur * (1 - k)).astype(np.uint8), img)
    if random.random() < 0.4: img = cv2.GaussianBlur(img, (0, 0), random.uniform(0.5, 1.5))
    if random.random() < 0.5:
        img = cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, random.randint(25, 80)])[1], 1)
    if random.random() < 0.3: img = np.clip(img + np.random.normal(0, 6, img.shape), 0, 255).astype(np.uint8)
    return np.ascontiguousarray(img), np.ascontiguousarray(m)


def _tensor(img):
    return torch.from_numpy(cv2.resize(img, TAM)[..., ::-1].copy()).permute(2, 0, 1).float() / 255.0


def entrenar(carpeta: Path, salida: Path, epocas: int = 25, lote: int = 8):
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    imgs = sorted((carpeta / "img").glob("*.jpg")); random.seed(0); random.shuffle(imgs)
    val, tr = imgs[: len(imgs) // 10], imgs[len(imgs) // 10:]
    carga = lambda f: (cv2.imread(str(f)), cv2.imread(str(f).replace("/img/", "/mask/").replace(".jpg", ".png"), 0))
    datos_tr = [carga(f) for f in tr]; datos_val = [carga(f) for f in val]
    net = UNet().to(dev); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=epocas * (len(datos_tr) // lote + 1))
    peso = torch.tensor([8.0], device=dev)                                 # las líneas son pocas píxeles
    mejor = 0.0
    for ep in range(epocas):
        net.train(); random.shuffle(datos_tr); perd = []
        for i in range(0, len(datos_tr), lote):
            xb, yb = [], []
            for img, m in datos_tr[i:i + lote]:
                a, b = _aumentar(img, m); xb.append(_tensor(a))
                yb.append(torch.from_numpy((cv2.resize(b, TAM, interpolation=cv2.INTER_NEAREST) > 0).astype(np.float32))[None])
            x, y = torch.stack(xb).to(dev), torch.stack(yb).to(dev)
            p = net(x); loss = F.binary_cross_entropy_with_logits(p, y, pos_weight=peso)
            s = torch.sigmoid(p); dice = 1 - (2 * (s * y).sum() + 1) / (s.sum() + y.sum() + 1)
            loss = loss + dice; opt.zero_grad(); loss.backward(); opt.step(); sched.step(); perd.append(loss.item())
        net.eval(); inter = uni = 0
        with torch.no_grad():
            for img, m in datos_val:
                p = torch.sigmoid(net(_tensor(img)[None].to(dev)))[0, 0].cpu().numpy() > 0.5
                g = cv2.resize(m, TAM, interpolation=cv2.INTER_NEAREST) > 0
                g2 = cv2.dilate(g.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0     # tolerancia de 1 px
                inter += (p & g2).sum(); uni += (p | g).sum()
        iou = inter / max(1, uni)
        print(f"época {ep + 1}/{epocas} pérdida {np.mean(perd):.3f} IoU val {iou:.3f}", flush=True)
        if iou > mejor: mejor = iou; torch.save(net.state_dict(), salida)
    print("mejor IoU", round(mejor, 3), "->", salida)


class SegmentadorLineas:
    def __init__(self, pesos, dev=None):
        self.dev = dev or ("mps" if torch.backends.mps.is_available() else "cpu")
        self.net = UNet().to(self.dev); self.net.load_state_dict(torch.load(pesos, map_location=self.dev)); self.net.eval()

    @torch.no_grad()
    def mascara(self, img, umbral=0.5):
        p = torch.sigmoid(self.net(_tensor(img)[None].to(self.dev)))[0, 0].cpu().numpy()
        return (cv2.resize(p, (img.shape[1], img.shape[0])) > umbral).astype(np.uint8) * 255


if __name__ == "__main__":
    if sys.argv[1] == "entrenar":
        entrenar(Path(sys.argv[2]), Path(sys.argv[3]), epocas=int(sys.argv[4]) if len(sys.argv) > 4 else 25)
