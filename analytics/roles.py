"""Roles y dibujo táctico de cada equipo (asignación por roles, idea de Bialkowski et al., 2014).

Las identidades se rompen (oclusiones, cortes): un mismo jugador acaba en decenas de tramos. Los ROLES no: en cada
instante cada jugador de campo ocupa uno de los n puestos del equipo (lateral izquierdo, mediocentro…) según su
posición respecto al resto. Así hay datos fiables por puesto aunque no se sepa quién es cada uno.

  1. Cada STEP_S, instantes con el equipo casi completo a la vista (≥ n − 1 jugadores de campo medidos).
  2. Posición relativa al centro del equipo, con el equipo atacando siempre hacia +x.
  3. Roles iniciales con KMeans; luego varias pasadas: en cada instante, asignación óptima jugador → rol (húngaro,
     distancia de Mahalanobis a la distribución de cada rol) y se recalculan medias y covarianzas.
  4. Nombre de cada rol por línea (defensa / medio / ataque) y banda; dibujo = jugadores por línea (p. ej. 4-3-3),
     también con y sin balón.
  5. Datos por rol: minutos, distancia, metros por minuto, alta intensidad, sprints (≥ 1 s), velocidad punta (media
     de 1 s), posición media; con la trayectoria completa del jugador mientras ocupa ese rol.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans

STEP_S = 0.5
ITERS = 6
STICKY, STICKY_S = 2.5, 1.5   # un jugador conserva su puesto salvo que otro encaje claramente mejor


def _direction(tr: pd.DataFrame, team: str, pitch) -> float:
    """+1 si el equipo ataca hacia x = L (su portero está en x pequeña), −1 si no."""
    gk = tr[(tr["team_label"] == team) & (tr["role"] == "goalkeeper") & ~tr["estimated"].astype(bool)]
    if len(gk) > 50:
        return 1.0 if gk["x"].median() < pitch.length / 2 else -1.0
    out = tr[(tr["team_label"] == team) & (tr["role"] == "player")]
    other = tr[(tr["team_label"] != team) & (tr["role"] == "player")]
    return 1.0 if out["x"].median() < other["x"].median() else -1.0


def direction_by_frame(tr: pd.DataFrame, team: str, pitch, fps: float, win_s: float = 120.0):
    """Dirección de ataque del equipo en cada fotograma (+1 hacia x = L). Los equipos cambian de campo en el
    descanso: por ventanas de win_s segundos se mira dónde está su portero (o, si no se ve, de qué lado queda el
    equipo respecto al rival) y se admite como mucho UN cambio (el descanso). Devuelve una función frame → ±1."""
    win = max(1, int(win_s * fps))
    t = tr[(tr["team_label"] == team) & ~tr["estimated"].astype(bool)]
    gk = t[t["role"] == "goalkeeper"]
    out = t[t["role"] == "player"]; opp = tr[(tr["team_label"] != team) & (tr["role"] == "player") & tr["team_label"].isin(["A", "B"])]
    nwin = int(tr["frame"].max() // win) + 1
    sig = np.zeros(nwin)
    g_med = gk.groupby(gk["frame"] // win)["x"].agg(["median", "size"])
    o_med = out.groupby(out["frame"] // win)["x"].median(); p_med = opp.groupby(opp["frame"] // win)["x"].median()
    for w in range(nwin):
        if w in g_med.index and g_med.loc[w, "size"] > 30:
            sig[w] = 1.0 if g_med.loc[w, "median"] < pitch.length / 2 else -1.0
        elif w in o_med.index and w in p_med.index:
            sig[w] = 0.3 * (1.0 if o_med[w] < p_med[w] else -1.0)     # pista débil
    if not np.any(sig):
        fn0 = lambda f: 1.0  # noqa: E731
        fn0.split = None
        return fn0
    # una sola división (descanso): la que mejor explica las ventanas
    best = None
    from . import partes
    sabido = partes.cambio()                               # dos vídeos, uno por parte: el cambio de campo no se adivina
    centro = (np.arange(nwin) + 0.5) * win
    ks = range(0, nwin + 1) if sabido is None else [int((centro < sabido).sum())]
    for k in ks:
        for first in (1.0, -1.0):
            pred = np.r_[np.full(k, first), np.full(nwin - k, -first)]
            sc = float((pred * sig).sum())
            if best is None or sc > best[0]:
                best = (sc, k, first)
    _, k, first = best
    # el sentido, según los saques de centro si los hay (el portero se asigna por posición y la posición a la vista
    # está sesgada hacia la portería que ataca el equipo que domina); el punto de cambio se queda
    from .tactics import kickoff_sides
    kos = kickoff_sides(tr, fps) if "estimated" in tr and "role" in tr else []
    if kos:
        agree = sum(1 if (first if f < (k * win if sabido is None else sabido) else -first) == (1.0 if (a0 == (team == "A")) else -1.0) else -1
                    for f, a0 in kos)
        if agree < 0:
            first = -first
    split = k * win if sabido is None else sabido
    fn = lambda f: first if f < split else -first  # noqa: E731
    fn.split = int(split) if 0 < k < nwin or sabido is not None else None   # fotograma del cambio de campo (descanso), si lo hubo
    return fn


def _lines(xs: np.ndarray) -> list[int]:
    """Agrupa las x medias de los roles en líneas (defensa → ataque) cortando en los huecos mayores."""
    order = np.argsort(xs); gaps = np.diff(xs[order])
    n = len(xs)
    k = 2 if n <= 5 else 3                               # fútbol 11/8/7: tres líneas; sala: dos
    srt = np.sort(gaps)[::-1]
    if False and n >= 9 and len(srt) >= 3:               # 4 líneas por huecos confunde laterales adelantados
        k = 4
    cuts = sorted(np.argsort(-gaps)[: k - 1])
    lab = np.zeros(n, int); cur = 0
    for i, idx in enumerate(order):
        lab[idx] = cur
        if i in cuts:
            cur += 1
    return lab.tolist()


# nombres por línea según cuántos hay, de izquierda (lateral +) a derecha (lateral −), atacando hacia +x
NAMES = {
    0: {1: ["Central"], 2: ["Central izquierdo", "Central derecho"], 3: ["Central izquierdo", "Central", "Central derecho"],
        4: ["Lateral izquierdo", "Central izquierdo", "Central derecho", "Lateral derecho"],
        5: ["Carrilero izquierdo", "Central izquierdo", "Central", "Central derecho", "Carrilero derecho"],
        6: ["Carrilero izquierdo", "Lateral izquierdo", "Central izquierdo", "Central derecho", "Lateral derecho", "Carrilero derecho"]},
    1: {1: ["Mediocentro"], 2: ["Mediocentro izquierdo", "Mediocentro derecho"],
        3: ["Interior izquierdo", "Mediocentro", "Interior derecho"],
        4: ["Medio izquierdo", "Mediocentro izquierdo", "Mediocentro derecho", "Medio derecho"],
        5: ["Medio izquierdo", "Interior izquierdo", "Mediocentro", "Interior derecho", "Medio derecho"],
        6: ["Medio izquierdo", "Interior izquierdo", "Mediocentro izquierdo", "Mediocentro derecho", "Interior derecho", "Medio derecho"]},
    2: {1: ["Delantero centro"], 2: ["Delantero izquierdo", "Delantero derecho"],
        3: ["Extremo izquierdo", "Delantero centro", "Extremo derecho"],
        4: ["Extremo izquierdo", "Delantero izquierdo", "Delantero derecho", "Extremo derecho"],
        5: ["Extremo izquierdo", "Mediapunta izquierdo", "Delantero centro", "Mediapunta derecho", "Extremo derecho"]},
    3: {1: ["Mediapunta"], 2: ["Mediapunta izquierdo", "Mediapunta derecho"],
        3: ["Extremo izquierdo", "Mediapunta", "Extremo derecho"],
        4: ["Extremo izquierdo", "Mediapunta izquierdo", "Mediapunta derecho", "Extremo derecho"],
        5: ["Extremo izquierdo", "Mediapunta izquierdo", "Mediapunta", "Mediapunta derecho", "Extremo derecho"]},
}


# Plantillas de fútbol 11 (10 jugadores de campo): x de la defensa (−1) al ataque (+1), y de izquierda (+1) a derecha (−1)
_D4 = [(-1, .75, "Lateral izquierdo"), (-1, .25, "Central izquierdo"), (-1, -.25, "Central derecho"), (-1, -.75, "Lateral derecho")]
_D3 = [(-1, .5, "Central izquierdo"), (-1, 0, "Central"), (-1, -.5, "Central derecho")]
_D5 = [(-.75, .9, "Carrilero izquierdo"), (-1, .45, "Central izquierdo"), (-1, 0, "Central"), (-1, -.45, "Central derecho"),
       (-.75, -.9, "Carrilero derecho")]
TEMPLATES = {
    "4-4-2": _D4 + [(0, .75, "Medio izquierdo"), (0, .25, "Mediocentro izquierdo"), (0, -.25, "Mediocentro derecho"),
                    (0, -.75, "Medio derecho"), (1, .25, "Delantero izquierdo"), (1, -.25, "Delantero derecho")],
    "4-3-3": _D4 + [(0, .45, "Interior izquierdo"), (-.15, 0, "Mediocentro"), (0, -.45, "Interior derecho"),
                    (.85, .75, "Extremo izquierdo"), (1, 0, "Delantero centro"), (.85, -.75, "Extremo derecho")],
    "4-2-3-1": _D4 + [(-.4, .25, "Pivote izquierdo"), (-.4, -.25, "Pivote derecho"), (.4, .75, "Extremo izquierdo"),
                      (.4, 0, "Mediapunta"), (.4, -.75, "Extremo derecho"), (1, 0, "Delantero centro")],
    "4-1-4-1": _D4 + [(-.5, 0, "Mediocentro defensivo"), (.15, .75, "Medio izquierdo"), (.15, .25, "Interior izquierdo"),
                      (.15, -.25, "Interior derecho"), (.15, -.75, "Medio derecho"), (1, 0, "Delantero centro")],
    "4-4-1-1": _D4 + [(0, .75, "Medio izquierdo"), (0, .25, "Mediocentro izquierdo"), (0, -.25, "Mediocentro derecho"),
                      (0, -.75, "Medio derecho"), (.55, 0, "Mediapunta"), (1, 0, "Delantero centro")],
    "3-5-2": _D3 + [(0, .9, "Carrilero izquierdo"), (0, .4, "Interior izquierdo"), (-.15, 0, "Mediocentro"),
                    (0, -.4, "Interior derecho"), (0, -.9, "Carrilero derecho"), (1, .25, "Delantero izquierdo"),
                    (1, -.25, "Delantero derecho")],
    "3-4-3": _D3 + [(0, .8, "Carrilero izquierdo"), (0, .25, "Mediocentro izquierdo"), (0, -.25, "Mediocentro derecho"),
                    (0, -.8, "Carrilero derecho"), (.85, .7, "Extremo izquierdo"), (1, 0, "Delantero centro"),
                    (.85, -.7, "Extremo derecho")],
    "3-4-2-1": _D3 + [(0, .8, "Carrilero izquierdo"), (0, .25, "Mediocentro izquierdo"), (0, -.25, "Mediocentro derecho"),
                      (0, -.8, "Carrilero derecho"), (.5, .3, "Mediapunta izquierdo"), (.5, -.3, "Mediapunta derecho"),
                      (1, 0, "Delantero centro")],
    "5-3-2": _D5 + [(0, .5, "Interior izquierdo"), (0, 0, "Mediocentro"), (0, -.5, "Interior derecho"),
                    (1, .25, "Delantero izquierdo"), (1, -.25, "Delantero derecho")],
    "5-4-1": _D5 + [(0, .75, "Medio izquierdo"), (0, .25, "Mediocentro izquierdo"), (0, -.25, "Mediocentro derecho"),
                    (0, -.75, "Medio derecho"), (1, 0, "Delantero centro")],
}


def match_template(mu: np.ndarray):
    """→ (dibujo, nombres por rol, coste) comparando las posiciones medias de los roles con las plantillas."""
    if len(mu) != 10:
        return None
    lo, hi = mu.min(0), mu.max(0)
    z = (mu - (lo + hi) / 2) / np.maximum((hi - lo) / 2, 1e-6)
    best, scores = None, []
    for name, slots in TEMPLATES.items():
        T = np.array([(x, y) for x, y, _ in slots], float)
        T = (T - (T.min(0) + T.max(0)) / 2) / np.maximum((T.max(0) - T.min(0)) / 2, 1e-6)
        cost = ((z[:, None, :] - T[None, :, :]) ** 2 * np.array([1.0, 0.7])).sum(-1)
        r, c = linear_sum_assignment(cost)
        tot = float(cost[r, c].sum())
        scores.append((tot, name))
        if best is None or tot < best[2]:
            names = [""] * 10
            for i, j in zip(r, c):
                names[i] = slots[j][2]
            best = (name, names, tot)
    # segunda plantilla casi igual de buena: el dibujo es ambiguo entre las dos (p. ej. 4-3-3 / 4-1-4-1)
    scores.sort()
    alt = scores[1][1] if len(scores) > 1 and scores[1][0] <= 1.25 * scores[0][0] + 0.05 else None
    return best + (alt,)


def _names(mu: np.ndarray, lines: list[int]) -> list[str]:
    nl = max(lines) + 1
    names = [""] * len(lines)
    for ln in range(nl):
        ks = sorted([k for k in range(len(lines)) if lines[k] == ln], key=lambda k: -mu[k, 1])
        tier = 0 if ln == 0 else (2 if ln == nl - 1 else (3 if nl == 4 and ln == 2 else 1))
        table = NAMES[tier].get(len(ks))
        for j, k in enumerate(ks):
            names[k] = table[j] if table else f"Línea {ln + 1} · {j + 1}"
    return names


def _heat(xy: np.ndarray, pitch, nx: int = 21, ny: int = 14) -> list:
    """Mapa de calor del puesto (rejilla nx × ny, atacando hacia +x), en milésimas del tiempo."""
    if not len(xy):
        return []
    h, _, _ = np.histogram2d(np.clip(xy[:, 0], 0, pitch.length - 1e-6), np.clip(xy[:, 1], 0, pitch.width - 1e-6),
                             bins=[nx, ny], range=[[0, pitch.length], [0, pitch.width]])
    return np.round(1000 * h / h.sum()).astype(int).tolist()



def detect(tracks: pd.DataFrame, possession: pd.DataFrame | None, fps: float, pitch,
           high_kmh: float | None = None, sprint_kmh: float | None = None) -> dict:
    high_kmh = high_kmh or pitch.high_kmh
    sprint_kmh = sprint_kmh or pitch.sprint_kmh
    n_out = pitch.players - 1
    step = max(1, int(round(STEP_S * fps)))
    tr = tracks.copy()
    tr["estimated"] = tr["estimated"].astype(bool)
    poss = None
    if possession is not None and len(possession) and "team" in possession:
        poss = possession.set_index("frame")["team"]
    result = {}
    for team in ("A", "B"):
        dir_f = direction_by_frame(tr, team, pitch, fps)
        p = tr[(tr["team_label"] == team) & (tr["role"] == "player") & ~tr["estimated"] & (tr["frame"] % step == 0)]
        p = p.dropna(subset=["x", "y"])
        frames, X, T, S, ABS = [], [], [], [], []
        for f, g in p.groupby("frame"):
            if len(g) < n_out - 1 or len(g) > n_out + 1:
                continue
            xy = g[["x", "y"]].to_numpy(float)
            d = dir_f(int(f))
            rel = xy - xy.mean(0)
            # atacando hacia +x, con la izquierda del equipo a lateral positivo. En el campo, y crece hacia la banda
            # de la cámara (y = 0 es la banda de enfrente): mirando a +x, la izquierda es y pequeña, así que el lateral
            # es −(y − ȳ). (Hasta el 24-11-2026 se usaba +(y − ȳ) y todos los puestos salían con el lado cambiado.)
            rel[:, 0] *= d; rel[:, 1] *= -d
            if d < 0:
                xy = np.c_[pitch.length - xy[:, 0], pitch.width - xy[:, 1]]   # posiciones absolutas, también atacando a +x
            frames.append(int(f)); X.append(rel); T.append(g["track_id"].to_numpy()); S.append(g["speed_kmh"].to_numpy(float))
            ABS.append(xy)
        if len(frames) * STEP_S < 180:                      # menos de 3 min con el equipo casi entero a la vista: no fiable
            result[team] = dict(available=False, samples=len(frames),
                                reason="la cámara casi nunca muestra al equipo completo (hacen falta 3 minutos)")
            continue
        allp = np.vstack(X)
        km = KMeans(n_out, n_init=10, random_state=0).fit(allp)
        mu = km.cluster_centers_.copy()
        cov = np.array([np.eye(2) * 25.0 for _ in range(n_out)])
        assign = []
        for _ in range(ITERS):
            inv = np.linalg.inv(cov)
            assign = []
            acc = [[] for _ in range(n_out)]
            prev: dict = {}                               # último puesto de cada jugador (para no cambiarlo por ruido)
            for f_, rel, tt in zip(frames, X, T):
                diff = rel[:, None, :] - mu[None, :, :]
                cost = np.einsum("pri,rij,prj->pr", diff, inv, diff) + np.log(np.linalg.det(cov))[None, :]
                for i_, t_ in enumerate(tt):
                    pv = prev.get(int(t_))
                    if pv is not None and f_ - pv[0] <= STICKY_S * fps:
                        cost[i_, pv[1]] -= STICKY
                r, c = linear_sum_assignment(cost)
                for i_, k_ in zip(r, c):
                    prev[int(tt[i_])] = (f_, int(k_))
                a = np.full(len(rel), -1); a[r] = c
                assign.append(a)
                for i, k in zip(r, c):
                    acc[k].append(rel[i])
            for k in range(n_out):
                if len(acc[k]) > 10:
                    v = np.array(acc[k]); mu[k] = v.mean(0)
                    cov[k] = np.cov(v.T) + np.eye(2) * 1.0
        # nombres y dibujo
        lines = _lines(mu[:, 0]); nl = max(lines) + 1
        per_line = [lines.count(i) for i in range(nl)]
        tm = match_template(mu)
        if tm:                                           # fútbol 11: la plantilla más parecida da dibujo y nombres
            names = tm[1]
        else:
            names = _names(mu, lines)
        formation = tm[0] if tm else "-".join(str(c) for c in per_line)
        formation_alt = tm[3] if tm else None
        # datos por rol, con la trayectoria completa de cada jugador (todos los fotogramas, no solo las muestras):
        # cada fotograma hereda el rol que tenía ese jugador en la muestra más cercana (±STEP_S/2)
        dt = step / fps
        period = max(1, int(15 * 60 * fps))                 # tramos de 15 minutos (evolución de la intensidad)
        n_per = int(max(frames) // period) + 1
        key = {(int(t_), int(f)): int(k) for f, a, tt in zip(frames, assign, T)
               for t_, k in zip(tt, a) if k >= 0}
        full = tr[(tr["team_label"] == team) & (tr["role"] == "player") & ~tr["estimated"]].dropna(subset=["x", "y"])
        full = full.sort_values(["track_id", "frame"])
        samp = (np.round(full["frame"].to_numpy() / step) * step).astype(int)
        rk = np.array([key.get((int(t_), int(f_)), -1) for t_, f_ in zip(full["track_id"].to_numpy(), samp)])
        full = full.assign(_rk=rk)
        full = full[full["_rk"] >= 0]
        # pasos entre fotogramas seguidos del mismo jugador en el mismo rol
        same = (full["track_id"].diff() == 0) & (full["frame"].diff() == 1) & (full["_rk"].diff() == 0)
        spd_all = full["speed_kmh"]
        # distancia y tiempo solo con velocidad fiable (sin tramos donde la calibración resbala)
        same = same & spd_all.notna()
        stepm = np.hypot(full["x"].diff(), full["y"].diff()).where(same, 0.0).fillna(0.0)
        timed = spd_all.notna().to_numpy()
        run_id = (~same).cumsum()                            # tramos seguidos (jugador + rol)
        roles = []
        for k in range(n_out):
            m = (full["_rk"] == k).to_numpy()
            fk = full[m]; sk = stepm[m]; vk = spd_all[m]; tk = timed[m]
            secs = len(fk) / fps
            minutes = secs / 60
            run_min = tk.sum() / fps / 60                    # minutos con velocidad fiable: base de m/min
            dist = float(sk.sum())
            hi = float(sk[vk >= high_kmh].sum())
            sprints, top = 0, np.nan
            for _, g in fk.assign(_run=run_id[m], _v=vk).groupby("_run"):
                v = g["_v"].to_numpy(float)
                fast = np.r_[v >= sprint_kmh, False]
                n_ = 0
                for x in fast:                               # sprint = al menos 1 s seguido por encima del umbral
                    if x:
                        n_ += 1
                    else:
                        sprints += n_ >= fps
                        n_ = 0
                if len(v) >= fps:                            # punta: máximo de la media de 1 s (convención GPS)
                    r1 = pd.Series(v).rolling(int(fps), min_periods=int(fps)).mean().max()
                    top = r1 if not np.isfinite(top) or r1 > top else top
            pidx = (fk["frame"].to_numpy() // period).astype(int)
            by_period = []
            for q in range(n_per):
                mq = pidx == q
                mins = (mq & tk).sum() / fps / 60
                by_period.append(round(float(sk[mq].sum() / mins), 1) if mins >= 2 else None)
            xy_abs = np.array([ab[np.nonzero(a == k)[0][0]] for a, ab in zip(assign, ABS) if (a == k).any()])
            if not len(xy_abs):
                xy_abs = np.zeros((0, 2))
            # con y sin balón (posesión de su equipo o del rival): m/min y alta intensidad por minuto
            split = {}
            if poss is not None:
                pt = poss.reindex(fk["frame"].to_numpy()).to_numpy()
                for lab_, msk in (("in", pt == team), ("out", (pt != team) & pd.notna(pt))):
                    mins_ = (msk & tk).sum() / fps / 60
                    split[lab_] = (round(float(sk[msk].sum() / mins_), 1) if mins_ >= 1 else None,
                                   round(float(sk[msk & (vk >= high_kmh).to_numpy()].sum() / mins_), 1) if mins_ >= 1 else None)
            roles.append(dict(id=k, name=names[k], line=lines[k], rel=[round(float(mu[k, 0]), 1), round(float(mu[k, 1]), 1)],
                              m_per_min_in=split.get("in", (None, None))[0], m_per_min_out=split.get("out", (None, None))[0],
                              hi_per_min_in=split.get("in", (None, None))[1], hi_per_min_out=split.get("out", (None, None))[1],
                              mean_xy=[round(float(v), 1) for v in (xy_abs.mean(0) if len(xy_abs) else [np.nan, np.nan])],
                              minutes=round(minutes, 1), distance_m=round(dist), m_per_min=round(dist / run_min, 1) if run_min >= 0.5 else None,
                              high_intensity_m=round(hi), sprints=int(sprints),
                              top_speed_kmh=round(float(top), 1) if np.isfinite(top) else None,
                              m_per_min_by_15=by_period, heat=_heat(xy_abs, pitch)))
        # dibujo con y sin balón
        def form_of(mask):
            sel = [x for x, m in zip(X, mask) if m]
            if len(sel) < 30:
                return None
            acc = [[] for _ in range(n_out)]
            for rel, a in zip([x for x, m in zip(X, mask) if m], [a for a, m in zip(assign, mask) if m]):
                for i, k in enumerate(a):
                    if k >= 0:
                        acc[k].append(rel[i])
            m2 = np.array([np.mean(v, axis=0) if v else mu[k] for k, v in enumerate(acc)])
            t2 = match_template(m2)
            if t2:
                return t2[0]
            l2 = _lines(m2[:, 0])
            return "-".join(str(l2.count(i)) for i in range(max(l2) + 1))
        if poss is not None:
            pt = poss.reindex(frames).to_numpy()
            f_in, f_out = form_of(pt == team), form_of((pt != team) & pd.notna(pt))
        else:
            f_in = f_out = None
        # altura de la defensa y largo del bloque (metros desde la propia portería)
        own = np.array([np.sort(ab[:, 0])[: per_line[0]].mean() for ab in ABS])   # ABS ya va atacando a +x
        length = np.array([np.ptp(ab[:, 0]) for ab in ABS]); wid = np.array([np.ptp(ab[:, 1]) for ab in ABS])
        assign_rows = [(f, team, int(t_), names[int(k)]) for f, a, tt in zip(frames, assign, T)
                       for t_, k in zip(tt, a) if k >= 0]
        result.setdefault("_assign", []).extend(assign_rows)
        result.setdefault("_halftime_frame", getattr(dir_f, "split", None))
        result[team] = dict(available=True, samples=len(frames), formation=formation, formation_alt=formation_alt, formation_in_possession=f_in,
                            formation_out_of_possession=f_out, attacks_first_half="+x" if dir_f(0) > 0 else "-x", roles=roles,
                            defensive_line_m=round(float(np.median(own)), 1), block_length_m=round(float(np.median(length)), 1),
                            block_width_m=round(float(np.median(wid)), 1))
    return result
