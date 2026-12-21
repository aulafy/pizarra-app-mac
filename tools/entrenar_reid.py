"""Entrena analytics/reid_red.RedReid con los recortes de tools/st2_reid_recortes.py.
Pérdida: identidad (entropía cruzada con suavizado) + tripleta con el más difícil del lote (P ids x K recortes).
Validación: rank-1 y mAP entre jugadores del mismo clip de val (consulta vs galería, fotogramas a ≥ 250 de distancia).
Uso: python tools/entrenar_reid.py --datos output/st2_reid --salida models/reid_st2.pt [--epocas 30]
"""
import argparse, random, time
from pathlib import Path
import cv2, numpy as np, torch, torch.nn.functional as F
import sys; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analytics.reid_red import RedReid, prep


def cargar(d: Path):
    X, Y, C, FR = [], [], [], []; ids = sorted(p.name for p in d.iterdir() if p.is_dir())
    for k, i in enumerate(ids):
        for f in (d / i).glob("*.jpg"):
            X.append(cv2.imread(str(f))); Y.append(k); C.append(i.split("_")[0]); FR.append(int(f.stem))
    return np.stack(X), np.array(Y), np.array(C), np.array(FR)


def aumentar(x: np.ndarray) -> np.ndarray:
    out = x.copy()
    for i in range(len(out)):
        if random.random() < 0.5:
            out[i] = out[i, :, ::-1]
        dx, dy = random.randint(-4, 4), random.randint(-8, 8)
        out[i] = np.roll(out[i], (dy, dx), (0, 1))
        out[i] = np.clip(out[i].astype(np.float32) * random.uniform(0.75, 1.25) + random.uniform(-20, 20), 0, 255)
        if random.random() < 0.5:                                   # borrado aleatorio
            h, w = random.randint(16, 48), random.randint(8, 24); y, xx = random.randint(0, 128 - h), random.randint(0, 64 - w)
            out[i, y:y + h, xx:xx + w] = random.randint(0, 255)
    return out


def triplete(e, y, m=0.3):
    e = F.normalize(e, dim=1); d = torch.cdist(e, e); same = y[:, None] == y[None]
    pos = (d * same).max(1).values; neg = (d + same * 9).min(1).values
    return F.relu(pos - neg + m).mean()


@torch.no_grad()
def embeber(net, X, dev, b=512):
    net.eval(); out = []
    for i in range(0, len(X), b):
        out.append(F.normalize(net(prep(X[i:i + b]).to(dev))[0], dim=1).cpu())
    net.train(); return torch.cat(out).numpy()


def validar(net, V, dev):
    X, Y, C, FR = V; E = embeber(net, X, dev); r1, aps = [], []
    rng = np.random.default_rng(0); q = rng.choice(len(X), min(1500, len(X)), replace=False)
    for i in q:
        g = (C == C[i]) & (np.abs(FR - FR[i]) >= 250)
        if not (g & (Y == Y[i])).any():
            continue
        s = E[g] @ E[i]; o = np.argsort(-s); m = (Y[g] == Y[i])[o]
        r1.append(m[0]); hits = np.cumsum(m); aps.append((hits[m] / (np.where(m)[0] + 1)).mean())
    return float(np.mean(r1)), float(np.mean(aps))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--datos", default="output/st2_reid"); ap.add_argument("--salida", default="models/reid_st2.pt")
    ap.add_argument("--epocas", type=int, default=30); ap.add_argument("--P", type=int, default=32); ap.add_argument("--K", type=int, default=4)
    a = ap.parse_args(); d = Path(a.datos)
    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    X, Y, _, _ = cargar(d / "train"); V = cargar(d / "val"); n_ids = int(Y.max()) + 1
    print(f"train {len(X)} recortes, {n_ids} ids; val {len(V[0])}; {dev}", flush=True)
    net = RedReid(n_ids=n_ids).to(dev); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=5e-4)
    por = [np.where(Y == k)[0] for k in range(n_ids)]; pasos = len(X) // (a.P * a.K)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=a.epocas * pasos); best = -1
    print("antes", validar(net, V, dev), flush=True)
    for ep in range(a.epocas):
        t0 = time.time(); tot = 0
        for _ in range(pasos):
            ids = random.sample(range(n_ids), a.P); idx = np.concatenate([np.random.choice(por[k], a.K, len(por[k]) < a.K) for k in ids])
            x = prep(aumentar(X[idx])).to(dev); y = torch.from_numpy(Y[idx]).to(dev)
            e, lg = net(x); loss = F.cross_entropy(lg, y, label_smoothing=0.1) + triplete(e, y)
            opt.zero_grad(); loss.backward(); opt.step(); sch.step(); tot += loss.item()
        r1, mAP = validar(net, V, dev)
        print(f"época {ep} pérdida {tot / pasos:.3f} rank1 {r1:.3f} mAP {mAP:.3f} {time.time() - t0:.0f}s", flush=True)
        if mAP > best:
            best = mAP; sd = {k: v for k, v in net.state_dict().items() if not k.startswith("cls.")}
            Path(a.salida).parent.mkdir(parents=True, exist_ok=True); torch.save(sd, a.salida)


if __name__ == "__main__":
    main()
