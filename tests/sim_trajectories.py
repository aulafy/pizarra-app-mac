"""Partidos sintéticos para medir la calibración por trayectorias (sin líneas: partidos de noche).

Genera posiciones de jugadores (m) en un campo del perfil, con:
  - balón que recorre el campo y se para en saques de banda, córners, saques de puerta y saques de centro;
  - dos equipos con su dibujo, que se desplazan y estrechan siguiendo al balón; los dos más cercanos van a por él
    (así alguien llega a la banda en un saque de banda, igual que en un partido de verdad);
  - porteros, árbitro y gente FUERA del campo (banquillos, entrenadores, público quieto en la banda);
  - cámaras realistas de partido amateur (trípode o Veo a pie de banda o en grada) y detección con ruido,
    pérdidas y algún falso positivo.
Uso como módulo: simulate_match(...), make_camera(...), detect(...). Como script: mide analytics.trajcal.
  .venv/bin/python tests/sim_trajectories.py [--matches 30] [--format f11]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analytics.profile import from_profile  # noqa: E402

IW, IH = 1920, 1080

# dibujos (u a lo largo hacia la portería rival, v a lo ancho), portero aparte
SHAPES = {
    11: [(0.2, 0.15), (0.18, 0.38), (0.18, 0.62), (0.2, 0.85), (0.45, 0.2), (0.42, 0.4), (0.42, 0.6), (0.45, 0.8),
         (0.7, 0.35), (0.7, 0.65)],
    8: [(0.2, 0.25), (0.18, 0.5), (0.2, 0.75), (0.45, 0.2), (0.42, 0.5), (0.45, 0.8), (0.72, 0.5)],
    7: [(0.2, 0.25), (0.2, 0.75), (0.45, 0.2), (0.42, 0.5), (0.45, 0.8), (0.72, 0.5)],
    5: [(0.25, 0.5), (0.5, 0.2), (0.5, 0.8), (0.75, 0.5)],
}


def simulate_match(pitch, minutes=10.0, hz=2.0, rng=None):
    """→ lista de fotogramas; cada uno: dict(people=array (n,2) m, kind=array de str, event=str|None, ball=(x,y))."""
    rng = rng or np.random.default_rng()
    L, W = pitch.length, pitch.width
    n_out = pitch.players - 1
    shape = np.array(SHAPES.get(pitch.players, SHAPES[7]))[:n_out]
    dt = 1.0 / hz
    n = int(minutes * 60 * hz)
    pos = {t: np.c_[shape[:, 0] * L / 2 if t == 0 else L - shape[:, 0] * L / 2, shape[:, 1] * W] for t in (0, 1)}
    gk = {0: np.array([1.0, W / 2]), 1: np.array([L - 1.0, W / 2])}
    ref = np.array([L / 2, W / 2 + 5])
    ball = np.array([L / 2, W / 2]); target = ball.copy(); stop, event = 0, "kickoff"
    attack = 0
    bench = np.c_[rng.uniform(L * 0.3, L * 0.7, 6), -rng.uniform(2.5, 5.0, 6)]                  # quietos fuera
    crowd = np.c_[rng.uniform(0, L, 8), rng.choice([-1.5, W + 2.0], 8)]               # público quieto en la banda
    frames = []
    for i in range(n):
        ev = None
        if stop > 0:
            stop -= 1
            if stop == 0:
                event = None
        elif np.linalg.norm(ball - target) < 1.0:
            r = rng.random()
            if r < 0.07:                                        # sale por la banda → saque de banda
                ball = np.array([rng.uniform(3, L - 3), rng.choice([0.0, W])]); stop, event = int(8 * hz), "throw_in"
                target = np.array([ball[0] + rng.normal(0, 8), W / 2 + rng.normal(0, W / 5)])
            elif r < 0.10:                                      # córner
                ball = np.array([rng.choice([0.0, L]), rng.choice([0.0, W])]); stop, event = int(15 * hz), "corner"
                target = np.array([abs(ball[0] - 8), W / 2 + rng.normal(0, 4)])
            elif r < 0.13:                                      # saque de puerta
                gx = rng.choice([5.0, L - 5.0]); ball = np.array([gx, W / 2 + rng.normal(0, 4)]); stop, event = int(12 * hz), "goal_kick"
                target = np.array([L / 2 + rng.normal(0, L / 6), rng.uniform(0.15, 0.85) * W])
            elif r < 0.135:                                     # gol → saque de centro
                ball = np.array([L / 2, W / 2]); stop, event = int(30 * hz), "kickoff"; target = ball + rng.normal(0, 3, 2)
                attack = 1 - attack
            else:                                               # pase / conducción
                d = np.array([rng.normal(0.15 * L * (1 if attack == 0 else -1), L / 5), rng.normal(0, W / 4)])
                target = np.clip(ball + d, [0.5, 0.5], [L - 0.5, W - 0.5])
                if rng.random() < 0.05:
                    attack = 1 - attack
        if stop == 0 or event in (None,):
            step = target - ball; dist = np.linalg.norm(step)
            ball = ball + step / max(dist, 1e-6) * min(dist, rng.uniform(4, 12) * dt)
        people, kind = [], []
        for t in (0, 1):
            sign = 1 if t == 0 else -1
            if event == "kickoff":                              # cada uno en su campo, abiertos a lo ancho
                home = np.c_[L / 2 - sign * (0.03 + (1 - shape[:, 0]) * 0.6) * L / 2, shape[:, 1] * W]
                if t == attack:
                    home[np.argmax(shape[:, 0])] = [L / 2 - sign * 0.5, W / 2]        # el que saca, en el centro
            else:
                bx = ball[0]
                base = (bx - sign * 0.32 * L) if t == attack else (bx - sign * 0.42 * L)
                spread = 0.5 * L
                home = np.c_[base + sign * shape[:, 0] * spread, W / 2 + (shape[:, 1] - 0.5) * W * 0.85
                             + 0.25 * (ball[1] - W / 2)]
            tgt = home.copy()
            dball = np.linalg.norm(pos[t] - ball, axis=1)
            for k in np.argsort(dball)[: 2 if event != "kickoff" else 0]:
                tgt[k] = ball + (rng.normal(0, 0.4, 2) if k == np.argmin(dball) else rng.normal(0, 3, 2))
            tgt = np.clip(tgt, [-0.4, -0.4], [L + 0.4, W + 0.4])
            step = tgt - pos[t]; dist = np.linalg.norm(step, axis=1, keepdims=True)
            pos[t] = pos[t] + step / np.maximum(dist, 1e-6) * np.minimum(dist, rng.uniform(2, 7, (n_out, 1)) * dt)
            pos[t] += rng.normal(0, 0.15, pos[t].shape)
            pos[t] = np.clip(pos[t], [-0.6, -0.6], [L + 0.6, W + 0.6])     # el que saca de banda pisa fuera un poco
            gx = 1.0 if t == 0 else L - 1.0
            gk[t] = gk[t] + 0.3 * (np.array([gx + sign * min(12, abs(ball[0] - gx) * 0.15), W / 2 + 0.3 * (ball[1] - W / 2)]) - gk[t])
            people += [*pos[t], gk[t]]; kind += ["player"] * n_out + ["goalkeeper"]
        ref = ref + 0.2 * (ball + np.array([-6, 8]) - ref)
        people.append(np.clip(ref, 0, [L, W])); kind.append("referee")
        people += list(bench) + list(crowd); kind += ["outside"] * (len(bench) + len(crowd))
        frames.append(dict(people=np.array(people), kind=np.array(kind), event=event, ball=ball.copy(), team=np.array(
            [0] * pitch.players + [1] * pitch.players + [-1] * (1 + len(bench) + len(crowd)))))
    return frames


def make_camera(pitch, rng, kind=None):
    """Cámara de partido amateur. kind: 'tripod' (móvil a pie de banda, 2-5 m), 'stand' (grada, 5-12 m),
    'veo' (mástil 6-8 m, gran angular). Devuelve (P 3x4 campo→imagen, H campo→imagen, info)."""
    L, W = pitch.length, pitch.width
    kind = kind or rng.choice(["tripod", "stand", "veo"])
    h = {"tripod": rng.uniform(2, 5), "stand": rng.uniform(5, 12), "veo": rng.uniform(6, 8)}[kind]
    back = {"tripod": rng.uniform(2, 6), "stand": rng.uniform(5, 25), "veo": rng.uniform(1, 3)}[kind]
    C = np.array([L / 2 + rng.normal(0, L * 0.05), -back, h])
    look = np.array([L / 2 + rng.normal(0, L * 0.03), W * rng.uniform(0.4, 0.6), 0])
    # vista de referencia de una cámara que gira sobre sí misma (los pies de todos los fotogramas se llevan aquí):
    # focal normal de móvil / cámara de vídeo; el campo puede salirse de los bordes de esta vista
    fwd = look - C; fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 0, 1.0]); right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R = np.stack([right, down, fwd])
    f = rng.uniform(900, 1700)
    K = np.array([[f, 0, IW / 2], [0, f, IH / 2], [0, 0, 1.0]])
    P = K @ np.c_[R, -R @ C]
    Hf2i = P[:, [0, 1, 3]]
    return P, Hf2i / np.linalg.norm(Hf2i), dict(kind=kind, C=C, f=f, look=look)   # sin cambiar el signo: w > 0 = delante


def project(H, XY):
    q = np.c_[XY, np.ones(len(XY))] @ H.T
    return q[:, :2] / q[:, 2:3], q[:, 2]


def detect(frames, Hf2i, rng, miss=0.12, px_sigma=2.5, fp_rate=0.05):
    """Pies detectados en imagen, como saldrían del detector + seguimiento: (frame, track, u, v, kind)."""
    rows = []
    for i, fr in enumerate(frames):
        uv, w = project(Hf2i, fr["people"])
        keep = (w > 0) & (rng.random(len(uv)) > miss)            # vista de referencia (mosaico): sin bordes
        noise = rng.normal(0, px_sigma, uv.shape)
        for j in np.nonzero(keep)[0]:
            rows.append((i, j, *(uv[j] + noise[j]), fr["kind"][j], int(fr["team"][j])))
        if rng.random() < fp_rate:                              # falso positivo suelto (cartel, sombra)
            j = rng.integers(len(uv)); rows.append((i, 1000 + i, *(uv[j] + rng.normal(0, 150, 2)), "fp", -1))
    return rows


def grid_error(H_est_i2f, Hf2i, pitch, step=2.0):
    """Error (m) en una rejilla del campo visible: dónde pondríamos a un jugador que está en cada punto."""
    gx, gy = np.meshgrid(np.arange(0, pitch.length + 0.01, step), np.arange(0, pitch.width + 0.01, step))
    G = np.c_[gx.ravel(), gy.ravel()]
    uv, w = project(Hf2i, G)
    vis = w > 0
    est, _ = project(H_est_i2f, uv[vis])
    e = np.linalg.norm(est - G[vis], axis=1)
    if not len(e):
        return float("nan"), float("nan")
    return float(np.median(e)), float(np.percentile(e, 95))


if __name__ == "__main__":
    from analytics import trajcal
    ap = argparse.ArgumentParser(); ap.add_argument("--matches", type=int, default=30); ap.add_argument("--format", default="f11")
    ap.add_argument("--minutes", type=float, default=10.0); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--camera", default="stand", help="stand (ve todo el campo) · tripod · veo (vista parcial)")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    pitch = from_profile({"format": a.format})
    res, npos, t0 = [], 0, time.time()
    for k in range(a.matches):
        frames = simulate_match(pitch, a.minutes, rng=rng)
        _, Hf2i, info = make_camera(pitch, rng, a.camera)
        rows = detect(frames, Hf2i, rng)
        npos += len(rows)
        H, diag = trajcal.solve(rows, IW, IH, pitch, fps=2.0)
        if H is None:
            res.append((info["kind"], np.nan, np.nan)); print(f"{k:>3} {info['kind']:>6} sin solución ({diag.get('why')})"); continue
        med, p95 = grid_error(H, Hf2i, pitch)
        res.append((info["kind"], med, p95))
        print(f"{k:>3} {info['kind']:>6} h={info['C'][2]:.1f} m · error mediana {med:.2f} m · p95 {p95:.2f} m", flush=True)
    arr = np.array([(r[1], r[2]) for r in res], float)
    ok = ~np.isnan(arr[:, 0])
    print(f"\n{a.format}: {a.matches} partidos, {npos:,} posiciones detectadas · resueltos {ok.sum()}/{len(ok)} · "
          f"error mediana {np.nanmedian(arr[:, 0]):.2f} m · p95 típico {np.nanmedian(arr[:, 1]):.2f} m · "
          f"peor p95 {np.nanmax(arr[:, 1]):.2f} m · {time.time() - t0:.0f} s")
