"""Afina los modelos de PnLCalib (puntos clave y líneas del campo) con el dataset amateur revisado.

Datos: web/dataset/labels.json (solo muestras "approved") + web/dataset/images/*.jpg (960x540).
Las etiquetas (mapas de calor) las genera PnLCalib proyectando su modelo de campo con la homografía,
igual que con WorldCup 2014. Se parte de los pesos ya entrenados (SV_kp / SV_lines).

Validación honesta: los fotogramas de un partido entero (--holdout) no se usan para entrenar.

Uso:
  .venv/bin/python train_pnl.py --kind kp    --holdout ferriolense_cardassar --epochs 30
  .venv/bin/python train_pnl.py --kind lines --holdout ferriolense_cardassar --epochs 30
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from PIL import Image
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).parent
PNL = ROOT / "third_party" / "PnLCalib"
sys.path.insert(0, str(PNL))
sys.path.insert(0, str(PNL / "sn_calibration" / "src"))   # soccerpitch, usado por los aumentos de datos

from model.cls_hrnet import get_cls_net  # noqa: E402
from model.cls_hrnet_l import get_cls_net as get_cls_net_l  # noqa: E402
from model.losses import MSELoss  # noqa: E402
from utils.utils_keypointsWC import KeypointsWCDB  # noqa: E402
from utils.utils_linesWC import LineKeypointsWCDB  # noqa: E402

DS = ROOT / "web" / "dataset"


class AmateurDataset(Dataset):
    def __init__(self, items, kind, train):
        self.items, self.kind = items, kind
        mod = __import__("model.transformsWC" if kind == "kp" else "model.transformsWC_l", fromlist=["transforms", "no_transforms"])
        self.transform = mod.transforms if train else mod.no_transforms

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]
        image = Image.open(DS / "images" / f"{it['id']}.jpg").convert("RGB")
        H = np.array(it["H"], dtype=np.float64)   # numpy: el código de PnLCalib divide en el sitio y torch moderno no lo permite
        H = H / H[2, 2]
        db = (KeypointsWCDB if self.kind == "kp" else LineKeypointsWCDB)(image, H, (960, 540))
        target, mask = db.get_tensor_w_mask()
        s = self.transform({"image": image, "target": target, "mask": mask})
        return s["image"], torch.as_tensor(s["target"]).float(), torch.as_tensor(s["mask"]).float()


def run_epoch(model, loader, loss_fn, device, opt=None):
    model.train(opt is not None)
    tot, n = 0.0, 0
    with torch.set_grad_enabled(opt is not None):
        for x, y, m in loader:
            x, y, m = x.to(device), y.to(device), m.to(device)
            out = model(x)
            loss = loss_fn(out, y, m.unsqueeze(-1).unsqueeze(-1))
            if opt is not None:
                opt.zero_grad()
                loss.backward()
                opt.step()
            tot += loss.item() * len(x)
            n += len(x)
    return tot / max(n, 1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--kind", choices=["kp", "lines"], required=True)
    p.add_argument("--holdout", default="", help="partido reservado para validar (no se entrena con él)")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--device", default="mps")
    p.add_argument("--experimental", type=int, default=0, help="usa propuestas con H (no aprobadas) y valida con fotogramas posteriores a este número; solo prueba")
    p.add_argument("--smoke", type=int, default=0, help="prueba de velocidad con N propuestas (no guarda pesos útiles)")
    a = p.parse_args()

    allitems = json.loads((DS / "labels.json").read_text())
    items = [x for x in allitems if x["status"] == "approved" and x["H"]]
    if a.smoke:
        items = [x for x in allitems if x["H"]][: a.smoke]
    val = [x for x in items if x["clip"] == a.holdout]
    train = [x for x in items if x["clip"] != a.holdout]
    if a.experimental:
        items = [x for x in allitems if x["H"] and x["status"] in ("approved", "proposed") and "transferencia" in x.get("source", "")]
        val = [x for x in items if x["frame"] >= a.experimental]
        train = [x for x in items if x["frame"] < a.experimental]
    if not val:  # sin partido reservado: 15 % al azar
        random.Random(0).shuffle(train)
        k = max(1, len(train) * 15 // 100)
        val, train = train[:k], train[k:]
    print(f"Entrenamiento: {len(train)} fotogramas · validación: {len(val)} ({a.holdout or 'al azar'})", flush=True)

    cfg = yaml.safe_load(open(PNL / "config" / ("hrnetv2_w48.yaml" if a.kind == "kp" else "hrnetv2_w48_l.yaml")))
    model = (get_cls_net if a.kind == "kp" else get_cls_net_l)(cfg)
    model.load_state_dict(torch.load(PNL / "weights" / ("SV_kp" if a.kind == "kp" else "SV_lines"), map_location="cpu", weights_only=True))
    model.to(a.device)

    tl = DataLoader(AmateurDataset(train, a.kind, True), batch_size=a.batch, shuffle=True, num_workers=0)
    vl = DataLoader(AmateurDataset(val, a.kind, False), batch_size=a.batch, shuffle=False, num_workers=0)
    loss_fn = MSELoss()
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=4, factor=0.5)
    out = PNL / "weights" / (f"SMOKE_{a.kind}" if a.smoke else (f"EXP_{a.kind}" if a.experimental else f"AMATEUR_{a.kind}"))
    v0 = run_epoch(model, vl, loss_fn, a.device)
    print(f"Pérdida de validación antes de afinar: {v0:.6f}", flush=True)
    best, bad = v0, 0
    for ep in range(1, a.epochs + 1):
        t0 = time.time()
        tr = run_epoch(model, tl, loss_fn, a.device, opt)
        va = run_epoch(model, vl, loss_fn, a.device)
        sched.step(va)
        mark = ""
        if va < best:
            best, bad, mark = va, 0, "  ← mejor, guardado"
            torch.save(model.state_dict(), out)
        else:
            bad += 1
        print(f"época {ep:3d}  entrenamiento {tr:.6f}  validación {va:.6f}  ({time.time() - t0:.0f} s){mark}", flush=True)
        if bad >= 8:
            print("Sin mejora en 8 épocas: parada temprana.")
            break
    print(f"Mejor validación: {best:.6f} (antes de afinar: {v0:.6f}) → {out}")
