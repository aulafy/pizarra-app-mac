"""Calibración por trayectorias: situar el campo SIN ver sus líneas (partidos de noche, líneas gastadas).

Idea: a lo largo del partido los pies de los jugadores barren el terreno de juego y no salen de él (salvo medio
metro al sacar de banda). En la imagen, el campo es un cuadrilátero (una homografía lleva rectas a rectas), así que
el borde de la nube de pies dibuja las bandas y las líneas de gol. Con las medidas reales del campo (perfil del
partido) eso basta para la homografía imagen → campo.

  1. Se quitan los tramos quietos (banquillo, entrenadores, público, carteles) y los sueltos (falsos positivos).
  2. Inicio: cuadrilátero que envuelve la nube (casco convexo robusto simplificado a 4 vértices).
  3. Ajuste de la homografía (8 parámetros) con dos fuerzas:
     - nadie fuera: cada pie fuera del campo cuesta lo que se sale (recortando el 1 % peor: gente que se cuela);
     - el campo no sobra: en cada lado, los pies más cercanos tienen que llegar a GAP metros de la línea
       (cuantil bajo de la distancia al lado). Los GAP salen de la simulación (tests/sim_trajectories.py).
     - (si hay) saques de centro: cada equipo en su campo → la línea central.
Para cámara fija (trípode, Veo). Cámara que gira: primero llevar los pies a una vista común (registro del fondo).
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy.optimize import least_squares

STATIC_PX = 0.012       # extensión del recorrido (fracción del ancho de imagen) por debajo de la cual un tramo está quieto
MIN_DET = 4
TRIM = 0.05             # fracción de puntos "fuera" que no cuentan (gente que se cuela, errores)
Q_FILL = 0.003          # cuantil de la distancia al lado que tiene que llegar a GAP
GAP = dict(x0=0.05, xL=0.1, y0=0.55, yW=0.75)     # de la simulación; afinar con partidos reales bien calibrados


def moving_points(rows, iw):
    """rows: (frame, track, u, v, ...) → array (n, 2) de pies de tramos que se mueven de verdad."""
    import pandas as pd
    d = pd.DataFrame([r[:4] for r in rows], columns=["frame", "track", "u", "v"])
    g = d.groupby("track")
    n = g.size()
    ext = np.hypot(g["u"].quantile(0.95) - g["u"].quantile(0.05), g["v"].quantile(0.95) - g["v"].quantile(0.05))
    keep = n.index[(n >= MIN_DET) & (ext > STATIC_PX * iw)]
    d = d[d["track"].isin(keep)]
    return d[["u", "v"]].to_numpy(float), d


def _support_line(P, normal_deg, q=0.997, delta=4.0, n_ang=121):
    """Recta de apoyo de un lado de la nube. normal_deg = (desde, hasta): dirección de la normal hacia FUERA de la nube
    (grados en la imagen: 0 = derecha, 90 = abajo, 180 = izquierda, 270 = arriba). Para cada dirección, la recta deja
    fuera solo (1 - q) de los puntos; gana la que más tramos distintos toca (saques de banda, carreras pegadas a la
    línea), no la que más puntos tiene cerca. Devuelve (a, b, c) con a·u + b·v + c = 0 y (a, b) la normal exterior."""
    best = None
    for ph in np.radians(np.linspace(*normal_deg, n_ang)):
        nrm = np.array([np.cos(ph), np.sin(ph)])
        s = P @ nrm
        c = np.quantile(s, q)
        touch = np.abs(s - c) < delta
        along = P[touch] @ np.array([-nrm[1], nrm[0]])
        contact = len(np.unique(np.floor(along / 25.0)))
        if best is None or contact > best[0]:
            best = (contact, nrm, c)
    _, nrm, c = best
    return np.array([nrm[0], nrm[1], -c])


def kickoff_lines(rows, n_players, fps=2.0, min_share=0.75, hold_s=3.0, still_px=25.0):
    """Saques de centro vistos en la imagen, sin calibrar: los dos equipos casi completos, una recta los separa del
    todo (cada uno en su campo) y así siguen, casi quietos, durante hold_s segundos seguidos (no basta con que en un
    fotograma suelto los equipos estén separados: pasa en mitad del juego). Devuelve [(pies eq. 0, pies eq. 1), ...]."""
    from sklearn.svm import LinearSVC
    import pandas as pd
    d = pd.DataFrame([(r[0], r[1], r[2], r[3], r[5]) for r in rows if len(r) > 5], columns=["frame", "track", "u", "v", "team"])
    d = d[d["team"].isin([0, 1])]
    sep = {}
    for f, g in d.groupby("frame"):
        c = g["team"].value_counts()
        if c.get(0, 0) < min_share * n_players or c.get(1, 0) < min_share * n_players:
            continue
        X = g[["u", "v"]].to_numpy(float); y = g["team"].to_numpy()
        mu, sd = X.mean(0), X.std(0) + 1e-9
        try:
            svm = LinearSVC(C=10.0, max_iter=5000).fit((X - mu) / sd, y)
        except Exception:  # noqa: BLE001
            continue
        if (svm.predict((X - mu) / sd) == y).all():
            sep[f] = g
    frames = sorted(sep)
    need = max(2, int(hold_s * fps))
    step = max(1, int(round(fps / 2.0)))
    out, run = [], []
    for f in frames + [None]:
        if f is not None and run and f - run[-1] <= 2 * step:
            run.append(f); continue
        if len(run) >= need:                            # tramo largo: comprobar que están casi quietos
            a, b = sep[run[0]].set_index("track"), sep[run[-1]].set_index("track")
            common = a.index.intersection(b.index)
            if len(common) >= min_share * n_players:
                mv = np.hypot(*(a.loc[common, ["u", "v"]].to_numpy() - b.loc[common, ["u", "v"]].to_numpy()).T)
                if np.median(mv) < still_px * len(run) / need:
                    g = sep[run[len(run) // 2]]
                    X = g[["u", "v"]].to_numpy(float); y = g["team"].to_numpy()
                    out.append((X[y == 0], X[y == 1]))
        run = [f] if f is not None else []
    return out


def _intersect(l1, l2):
    p = np.cross(l1, l2)
    return p[:2] / p[2]


def _quad_init(P, iw, ih, return_lines=False):
    """Cuadrilátero inicial (imagen) en el orden de las esquinas del campo (0,0), (L,0), (L,W), (0,W):
    la banda cercana a la cámara (abajo en la imagen) es y = 0 y x crece hacia la derecha. Cada lado es la recta de
    apoyo de la nube de pies: bandas casi horizontales, líneas de gol inclinadas a izquierda y derecha."""
    near = _support_line(P, (50, 130))                  # banda cercana: abajo en la imagen
    far = _support_line(P, (230, 310))                  # banda lejana: arriba
    left = _support_line(P, (100, 260))                 # línea de gol izquierda (en vistas cercanas, casi horizontal)
    right = _support_line(P, (-80, 80))
    bl, br = _intersect(near, left), _intersect(near, right)
    tr, tl = _intersect(far, right), _intersect(far, left)
    quad = np.array([bl, br, tr, tl])
    return (quad, dict(near=near, far=far, left=left, right=right)) if return_lines else quad


def _apply(Hv, P):
    H = np.r_[Hv, 1.0].reshape(3, 3)
    q = np.c_[P, np.ones(len(P))] @ H.T
    return q[:, :2] / q[:, 2:3], q[:, 2]


def solve(rows, iw, ih, pitch, fps=None, kickoffs=None, return_points=False, th_true=None):
    """→ (H imagen→campo o None, diagnóstico)."""
    L, W = pitch.length, pitch.width
    P, _ = moving_points(rows, iw)
    if len(P) < 500:
        return None, dict(why="pocas posiciones de jugadores en movimiento", n=len(P))
    rng = np.random.default_rng(0)
    if len(P) > 40000:
        P = P[rng.choice(len(P), 40000, replace=False)]
    quad, lines = _quad_init(P, iw, ih, return_lines=True)
    kicks = kickoff_lines(rows, pitch.players, fps=fps or 2.0) if len(rows) and len(rows[0]) > 5 else []
    corners = np.array([[0, 0], [L, 0], [L, W], [0, W]], float)
    sw = np.sqrt(1.0 / len(P))
    xs = np.linspace(0, L, 40)

    # 1) cámara que lleva las esquinas del campo al cuadrilátero inicial (posición, orientación, focal)
    def cam_H(th):
        return camera_H(th, iw, ih)

    def line_d(Hf2i, pts_field, ln):
        uv, w = project(Hf2i, pts_field)
        return np.where(w > 0, (uv @ ln[:2] + ln[2]) / np.hypot(*ln[:2]), 200.0)

    # La banda lejana es la menos fiable (lejos, comprimida, ruidosa): la cámara se ajusta con la banda cercana y las
    # dos líneas de gol; la banda lejana sale de la geometría de la cámara y de que los pies lleguen hasta ella.
    ys = np.linspace(0, W, 30)

    def r_init(th):
        Hf2i = cam_H(th)
        uv, w = project(Hf2i, corners[:2])
        return np.r_[((uv - quad[:2]) / 50.0).ravel(), np.minimum(w, 0) * 100,
                     line_d(Hf2i, np.c_[np.zeros(30), ys], lines["left"]) / 50.0,
                     line_d(Hf2i, np.c_[np.full(30, L), ys], lines["right"]) / 50.0]

    best0 = None
    for back in (10.0, 25.0, 50.0):
        for hgt in (4.0, 10.0):
            th0 = np.array([L / 2, -back, hgt, 0.0, np.arctan2(hgt, back + W / 2), 0.0, np.log(1500.0)])
            try:
                r = least_squares(r_init, th0, max_nfev=300)
            except Exception:  # noqa: BLE001
                continue
            if best0 is None or r.cost < best0.cost:
                best0 = r
    th_init = best0.x

    # 2) ajuste: bandas sobre sus rectas de apoyo + nadie fuera + el campo no sobra
    near, far = lines["near"], lines["far"]

    def resid(th):
        Hf2i = cam_H(th)
        try:
            Hi2f = np.linalg.inv(Hf2i)
        except np.linalg.LinAlgError:
            return np.full(len(P) + 84, 50.0)
        rl = []
        for A, B in kicks:                               # cada equipo en su mitad (cualquiera de las dos)
            xa, xb = project(Hi_k := np.linalg.inv(Hf2i), A)[0][:, 0], project(Hi_k, B)[0][:, 0]
            p1 = np.maximum(xa - L / 2, 0).sum() + np.maximum(L / 2 - xb, 0).sum()
            p2 = np.maximum(L / 2 - xa, 0).sum() + np.maximum(xb - L / 2, 0).sum()
            rl.append(np.array([min(p1, p2) / np.sqrt(len(kicks))]))
        # las rectas de apoyo quedan algo por fuera de las líneas reales (ruido, el que pisa al sacar): solo orientan
        rl += [np.zeros(1)]                              # las rectas de apoyo solo sirven para el arranque
        X, w = project(Hi2f, P)
        out = np.maximum.reduce([-X[:, 0], X[:, 0] - L, -X[:, 1], X[:, 1] - W, np.zeros(len(X))])
        out = np.where(w <= 0, 20.0, np.minimum(out, 20.0))
        k = int(len(out) * (1 - TRIM))
        o = np.sort(out)[:k] * sw * 6.0
        Xi = X[out == 0]
        if len(Xi) < 50:
            q = np.full(4, 50.0)
        else:
            q = np.array([np.quantile(Xi[:, 0], Q_FILL) - GAP["x0"], (L - np.quantile(Xi[:, 0], 1 - Q_FILL)) - GAP["xL"],
                          np.quantile(Xi[:, 1], Q_FILL) - GAP["y0"], (W - np.quantile(Xi[:, 1], 1 - Q_FILL)) - GAP["yW"]])
        resid.parts = dict(kick=sum(float(np.sum(x ** 2)) for x in rl[:len(kicks)]),
                           lines=float(sum(np.sum(np.minimum(x, 50) ** 2) for x in rl[len(kicks):])),
                           out=float(np.sum(o ** 2)), fill=[round(float(v), 2) for v in q])
        return np.r_[np.concatenate(rl), o, q]

    best = None
    starts = [th_init]
    for dx in (-30.0, -15.0, 15.0, 30.0):               # el campo puede "deslizarse" a lo largo de la banda
        t2 = th_init.copy(); t2[0] += dx * L / 105.0
        starts.append(least_squares(lambda t: np.r_[r_init(t)[:4], (t[0] - t2[0]) * 0.2], t2, max_nfev=200).x)
    for th in starts:
        try:
            r = least_squares(resid, th, loss="soft_l1", f_scale=0.5, x_scale="jac", max_nfev=300)
        except Exception:  # noqa: BLE001
            continue
        if best is None or r.cost < best.cost:
            best = r
    if best is None:
        return None, dict(why="no converge", n=len(P))
    Hf2i = cam_H(best.x)
    H = np.linalg.inv(Hf2i); H = H / H[2, 2]
    X, w = project(H, P)
    out = np.maximum.reduce([-X[:, 0], X[:, 0] - L, -X[:, 1], X[:, 1] - W, np.zeros(len(X))])
    rr = resid(best.x)
    if th_true is not None:                              # solo para depurar con datos sintéticos
        resid(best.x); ps = dict(resid.parts)
        rt = resid(np.asarray(th_true, float)); print("   partes solución", ps, "\n   partes verdad  ", resid.parts)
        print(f"   coste solución {0.5 * np.sum(np.log1p(rr ** 2 / 0.25) * 0.25):.3f} · coste verdad "
              f"{0.5 * np.sum(np.log1p(rt ** 2 / 0.25) * 0.25):.3f} · init {np.round(th_init[:3], 1)} → {np.round(best.x[:3], 1)}")
    diag = dict(why=None, n=len(P), kickoffs=len(kicks), outside_share=float((out > 0.5).mean()), cost=float(best.cost),
                fill=[float(v) for v in rr[-4:]], camera=dict(C=[float(v) for v in best.x[:3]], f=float(np.exp(best.x[6]))))
    return (H, diag) if not return_points else (H, diag, P)


def camera_H(th, iw, ih):
    """Homografía campo → imagen de una cámara de píxeles cuadrados y centro óptico en el centro de la imagen.
    th = (Cx, Cy, Cz, giro, inclinación, alabeo, log f)."""
    Cx, Cy, Cz, yaw, pitch, roll, lf = th
    f = np.exp(lf)
    # mirando hacia +y (hacia el campo) girando 'yaw' en el plano y bajando 'pitch'
    fwd = np.array([np.sin(yaw) * np.cos(pitch), np.cos(yaw) * np.cos(pitch), -np.sin(pitch)])
    right0 = np.array([np.cos(yaw), -np.sin(yaw), 0.0])
    down0 = np.cross(fwd, right0)
    right = np.cos(roll) * right0 + np.sin(roll) * down0
    down = np.cross(fwd, right)
    R = np.stack([right, down, fwd])
    K = np.array([[f, 0, iw / 2], [0, f, ih / 2], [0, 0, 1.0]])
    C = np.array([Cx, Cy, Cz])
    P = K @ np.c_[R, -R @ C]
    Hm = P[:, [0, 1, 3]]
    return Hm / np.linalg.norm(Hm)


def project(H, XY):
    q = np.c_[XY, np.ones(len(XY))] @ H.T
    return q[:, :2] / q[:, 2:3], q[:, 2]
