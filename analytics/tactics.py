"""Detectores tácticos deterministas ("lo exacto decide").

Cada detector es una regla medida sobre las posiciones en metros, sin modelos de lenguaje.
Devuelve "momentos": tramos del partido con equipo, tipo, valor medido, jugadores implicados
y si es un fallo o un acierto. El entrenador los valida en la interfaz (✓/✗).

Convenciones
- Campo de 105 x 68 m. x a lo largo, y a lo ancho.
- "g" = distancia a la propia portería del equipo (depende de hacia dónde ataca).
- Solo se evalúan frames con al menos MIN_VISIBLE jugadores de campo del equipo en imagen:
  con cámara de retransmisión muchas veces no se ve a todo el equipo.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

from .metrics import POSSESSION_MIN_FRAMES

L, W = 105.0, 68.0

TH = dict(
    min_visible=7,          # jugadores de campo visibles para evaluar la forma del equipo
    min_visible_line=9,     # para la última línea hace falta ver a casi todos (si no, entra un medio)
    gk_gap_m=8.0,           # jugador en su área 8 m por detrás del siguiente = portero mal clasificado
    defender_share=0.5,     # defensa = entre los 4 más retrasados en >= 50 % de los frames en que se ve
    long_block_m=35.0,      # equipo partido sin balón
    long_block_s=2.0,
    stagger_m=7.0,          # escalón en la última línea
    stagger_s=1.5,
    cb_gap_m=18.0,          # hueco entre los dos defensas centrales
    cb_gap_s=1.5,
    zone_radius_m=15.0,     # zona del balón
    zone_diff=2,            # atacantes - defensores
    zone_s=1.0,
    narrow_m=25.0,          # ataque estrecho
    narrow_s=3.0,
    press_radius_m=5.0,     # presión tras pérdida
    press_window_s=3.0,
    recovery_players=6,     # repliegue: jugadores por detrás del balón
    recovery_slow_s=5.0,
    recovery_window_s=8.0,
    merge_gap_s=1.0,
)

TH_F11 = dict(TH)            # umbrales de fútbol 11 (105 x 68); use_pitch los adapta a otros campos
BOX_D, BOX_HW = 16.5, 20.16


def use_pitch(pitch) -> dict:
    """Adapta geometría y umbrales al campo del partido (analytics/profile.py). Fútbol 11 de 105 x 68: sin cambios."""
    global L, W, BOX_D, BOX_HW, TH
    from .profile import DEFAULT
    pitch = pitch or DEFAULT
    L, W, BOX_D, BOX_HW = pitch.length, pitch.width, pitch.box_depth, pitch.box_half_w
    k = pitch.scale()
    th = dict(TH_F11)
    for key in ("gk_gap_m", "long_block_m", "stagger_m", "cb_gap_m", "zone_radius_m", "narrow_m", "press_radius_m"):
        th[key] = round(TH_F11[key] * k, 1)
    th["min_visible"] = pitch.min_visible(0.7)        # 11 → 7
    th["min_visible_line"] = pitch.min_visible(0.9)   # 11 → 9
    th["recovery_players"] = pitch.min_visible(0.6)   # 11 → 6
    TH = th
    return th


LABELS = {
    "bloque_largo": "Equipo partido",
    "linea_desalineada": "Línea desalineada",
    "hueco_centrales": "Hueco entre centrales",
    "inferioridad_balon": "Inferioridad junto al balón",
    "salida_sin_apoyos": "Salida sin apoyos",
    "ataque_estrecho": "Ataque estrecho",
    "sin_presion": "Pérdida sin presión",
    "presion_inmediata": "Presión tras pérdida",
    "repliegue_lento": "Repliegue lento",
}


@dataclass
class Moment:
    id: str
    type: str
    kind: str            # "fallo" | "acierto"
    team: str            # equipo al que se atribuye
    start: int           # frame
    end: int
    t: float             # segundo de inicio
    dur: float
    value: float         # valor medido principal
    extra: dict
    players: list        # etiquetas implicadas
    score: float         # gravedad relativa (para ordenar)


def _episodes(mask: np.ndarray, min_len: int, gap: int) -> list[tuple[int, int]]:
    """Tramos True de al menos min_len frames, uniendo huecos de <= gap frames."""
    runs, start = [], None
    for i, v in enumerate(np.append(mask, False)):
        if v and start is None:
            start = i
        elif not v and start is not None:
            runs.append([start, i - 1])
            start = None
    merged = []
    for r in runs:
        if merged and r[0] - merged[-1][1] - 1 <= gap:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    return [(s, e) for s, e in merged if e - s + 1 >= min_len]


_KO_CACHE: dict = {}


def kickoff_sides(tracks: pd.DataFrame, fps: float) -> list[tuple[int, bool]]:
    """Saques de centro reconocidos y, en cada uno, si el equipo A defiende la portería de x=0 (su mediana está en su
    campo). Es la prueba más fiable de qué campo defiende cada equipo: en el saque todos están en su mitad.

    La posición media de los jugadores A LA VISTA engaña: la cámara sigue al balón, y el equipo que domina sale casi
    siempre cerca de la portería que ataca (en City–Liverpool invertía la primera parte entera)."""
    import analytics.shots as _sh
    t = tracks[~tracks["estimated"].astype(bool) & (tracks["role"] == "player") & tracks["team_label"].isin(["A", "B"])]
    if not len(t):
        return []
    key = (len(t), int(t["frame"].sum()), round(float(t["x"].sum()), 1), _sh.HALF)
    if key in _KO_CACHE:
        return _KO_CACHE[key]
    out = []
    for f in _sh.kickoffs(tracks, fps, int(t["frame"].max()) + 1):
        g = t[(t["frame"] >= f) & (t["frame"] <= f + int(_sh.SAQUE_HOLD_S * fps))]
        ma, mb = g[g["team_label"] == "A"]["x"].median(), g[g["team_label"] == "B"]["x"].median()
        if np.isfinite(ma) and np.isfinite(mb) and (ma < _sh.HALF) != (mb < _sh.HALF):
            out.append((int(f), bool(ma < _sh.HALF)))
    _KO_CACHE.clear(); _KO_CACHE[key] = out
    return out


def _directions(tracks: pd.DataFrame, n: int, fps: float, window_s: float = 180) -> np.ndarray:
    """dirs[f, k] = +1 si el equipo k (0=A, 1=B) defiende la portería de x=0, -1 si la de x=105.

    Por ventanas: el equipo cuyos jugadores DE CAMPO tienen la x media más baja defiende x=0. No se usa el portero:
    su equipo se asigna por posición y con cámara parcial puede estar mal (en un partido real invertía la dirección
    de toda la primera parte). Después se impone que haya como mucho UN cambio de campo (el descanso): se elige el
    punto de cambio (o ninguno) que más ventanas explica.
    """
    win = max(1, int(window_s * fps))
    starts = list(range(0, n, win))
    out = tracks[tracks["role"] == "player"]
    votes = []
    for w0 in starts:
        sub = out[(out["frame"] >= w0) & (out["frame"] < w0 + win)]
        ca, cb = (sub[sub["team_label"] == t]["x"].mean() for t in "AB")
        votes.append(0 if (np.isnan(ca) or np.isnan(cb)) else (1 if ca <= cb else -1))
    votes = np.array(votes)
    best, best_score = (1, len(votes)), -1
    from . import partes
    sabido = partes.cambio()                               # dos vídeos, uno por parte: el cambio de campo no se adivina
    cuts = range(0, len(votes) + 1) if sabido is None else [int(sum(w0 + win / 2 < sabido for w0 in starts))]
    for first in (1, -1):
        for cut in cuts:            # cut = primera ventana de la segunda parte
            pattern = np.r_[np.full(cut, first), np.full(len(votes) - cut, -first)]
            score = int(np.sum(votes * pattern > 0))
            if score > best_score:
                best, best_score = (first, cut), score
    first, cut = best
    # el punto de cambio (descanso) sale bien de las ventanas aunque estén sesgadas, porque el sesgo también cambia de
    # signo; el sentido lo deciden los saques de centro si los hay
    kos = kickoff_sides(tracks, fps) if "role" in tracks and "estimated" in tracks else []
    if kos:
        agree = sum(1 if (first if ((f // win) < cut if sabido is None else f < sabido) else -first) == (1 if a0 else -1) else -1 for f, a0 in kos)
        if agree < 0:
            first = -first
    dirs = np.ones((n, 2))
    for i, w0 in enumerate(starts):
        sign_a = first if i < cut else -first
        dirs[w0:w0 + win, 0] = sign_a
        dirs[w0:w0 + win, 1] = -sign_a
    if sabido is not None:
        dirs[:sabido] = first, -first
        dirs[sabido:] = -first, first
    return dirs


def _fix_goalkeepers(tracks: pd.DataFrame, dirs: np.ndarray) -> pd.DataFrame:
    """Reetiqueta como portero a los "jugadores" que actúan como tal.

    El detector a veces clasifica al portero como jugador de campo (camiseta distinta pero
    sin el contexto del área). Si un track es el más retrasado de su equipo en >= 60 % de
    sus frames y su posición mediana está dentro del área, se trata como portero.
    """
    out = tracks[tracks["role"] == "player"].copy()
    k = out["team_label"].map({"A": 0, "B": 1})
    sign = dirs[out["frame"].to_numpy(), k.fillna(0).astype(int).to_numpy()]
    out["g"] = np.where(sign > 0, out["x"], L - out["x"])
    deepest = out.loc[out.groupby(["frame", "team_label"])["g"].idxmin(), "track_id"]
    share = deepest.value_counts() / out.groupby("track_id").size()
    med = out.groupby("track_id").agg(g=("g", "median"), y=("y", "median"))
    gk = [tid for tid, s in share.items()
          if s >= 0.6 and med.loc[tid, "g"] < BOX_D and abs(med.loc[tid, "y"] - W / 2) < BOX_HW]
    tracks.loc[tracks["track_id"].isin(gk), "role"] = "goalkeeper"
    return tracks


def _defenders(tracks: pd.DataFrame, dirs: np.ndarray, fps: float) -> dict[str, set]:
    """Defensas de cada equipo: entre los 4 jugadores de campo más retrasados en al menos
    defender_share de los frames en que el equipo se ve casi entero."""
    out = tracks[tracks["role"] == "player"].dropna(subset=["team_label"]).copy()
    k = out["team_label"].map({"A": 0, "B": 1}).astype(int).to_numpy()
    sign = dirs[out["frame"].to_numpy(), k]
    out["g"] = np.where(sign > 0, out["x"], L - out["x"])
    visible = out.groupby(["frame", "team_label"])["g"].transform("size")
    out = out[visible >= TH["min_visible_line"]]
    out["rank"] = out.groupby(["frame", "team_label"])["g"].rank(method="first")
    stats = out.assign(back=out["rank"] <= 4).groupby(["team_label", "label"]).agg(
        share=("back", "mean"), frames=("back", "size"))
    stats = stats[(stats["share"] >= TH["defender_share"]) & (stats["frames"] >= 2 * fps)]
    return {t: set(stats.loc[t].index) if t in stats.index.get_level_values(0) else set() for t in "AB"}


def detect(tracks: pd.DataFrame, ball: pd.DataFrame, possession: pd.DataFrame,
           events: pd.DataFrame, fps: float, n: int, pitch=None) -> list[dict]:
    th = use_pitch(pitch)
    tracks = tracks.dropna(subset=["x", "y"]).copy()
    if "estimated" in tracks:
        tracks = tracks[~tracks["estimated"].astype(bool)]   # los detectores solo usan posiciones medidas
    dirs = _directions(tracks, n, fps)
    tracks = _fix_goalkeepers(tracks, dirs)
    defenders = _defenders(tracks, dirs, fps)
    poss_team = possession.set_index("frame")["team"].reindex(range(n)).to_numpy()
    bxy = ball.set_index("frame")[["x", "y"]].reindex(range(n)).to_numpy()

    teams = {"A": 0, "B": 1}
    nan = lambda: np.full(n, np.nan)  # noqa: E731
    depth = {t: nan() for t in teams}; width = {t: nan() for t in teams}
    stagger = {t: nan() for t in teams}; cbgap = {t: nan() for t in teams}
    zone = {t: nan() for t in teams}; zone_att = {t: nan() for t in teams}
    zone_att_who: dict[str, dict[int, tuple]] = {t: {} for t in teams}
    # segundos que lleva el mismo equipo con el balón: con un rival presionando encima, el jugador más cercano al balón
    # cambia un instante de equipo; eso no es que el rival lo tenga (ni que el propio equipo esté defendiendo)
    held = np.zeros(n)
    for i in range(1, n):
        held[i] = held[i - 1] + 1 if isinstance(poss_team[i], str) and poss_team[i] == poss_team[i - 1] else 0
    stable = held >= 1.5 * fps
    stag_who: dict[str, dict[int, list]] = {t: {} for t in teams}
    cb_who: dict[str, dict[int, list]] = {t: {} for t in teams}
    zone_who: dict[str, dict[int, tuple]] = {t: {} for t in teams}

    for f, fr in tracks.groupby("frame"):
        f = int(f)
        for t, k in teams.items():
            mine = fr[(fr["team_label"] == t) & (fr["role"] == "player")]
            if len(mine) < th["min_visible"]:
                continue
            g = mine["x"].to_numpy() if dirs[f, k] > 0 else L - mine["x"].to_numpy()
            y = mine["y"].to_numpy()
            # Portero mal clasificado como jugador de campo: el más retrasado, dentro de su área
            # y muy por detrás del siguiente. Se excluye de la forma del equipo.
            order = np.argsort(g)
            i0, i1 = order[0], order[1]
            if g[i0] < BOX_D and abs(y[i0] - W / 2) < BOX_HW and g[i1] - g[i0] > th["gk_gap_m"]:
                keep = np.ones(len(g), bool); keep[i0] = False
                mine, g, y = mine[keep], g[keep], y[keep]
            depth[t][f] = g.max() - g.min()
            width[t][f] = y.max() - y.min()
            if len(mine) < th["min_visible_line"]:
                continue
            # Última línea: los defensas del equipo (rol estable en el partido) que se ven en este frame
            labels_all = mine["label"].to_numpy()
            back = np.array([i for i, lab in enumerate(labels_all) if lab in defenders[t]], dtype=int)
            if len(back) < 3:
                continue
            stagger[t][f] = g[back].max() - g[back].min()
            labels = mine["label"].to_numpy()
            outlier = back[np.argmax(np.abs(g[back] - np.median(g[back])))]
            stag_who[t][f] = [labels[outlier]] + [labels[i] for i in back if i != outlier]
            # Centrales: los dos jugadores de la última línea más cercanos al centro del campo
            central = back[np.argsort(np.abs(y[back] - W / 2))[:2]]
            c1, c2 = sorted(central, key=lambda i: y[i])
            cbgap[t][f] = y[c2] - y[c1]
            cb_who[t][f] = [labels[c1], labels[c2]]
        # junto al balón, con posesión estable: inferioridad del que defiende y apoyos del que lo tiene
        if not np.isnan(bxy[f, 0]) and isinstance(poss_team[f], str) and stable[f]:
            att_t = poss_team[f]
            def_t = "B" if att_t == "A" else "A"
            near = fr[np.hypot(fr["x"] - bxy[f, 0], fr["y"] - bxy[f, 1]) < th["zone_radius_m"]]
            na = int(((near["team_label"] == att_t) & (near["role"] == "player")).sum())
            nd = int((near["team_label"] == def_t).sum())
            zone[def_t][f] = na - nd if na >= 3 else np.nan
            zone_who[def_t][f] = (na, nd)
            # el que tiene el balón: rivales cerca frente a compañeros (sin contar al poseedor) para apoyar
            zone_att[att_t][f] = nd - (na - 1) if nd >= 3 else np.nan
            zone_att_who[att_t][f] = (nd, max(0, na - 1))

    moments: list[Moment] = []
    sec = lambda s: max(1, int(round(s * fps)))  # noqa: E731
    gap = sec(th["merge_gap_s"])

    def add(type_, kind, team, s, e, value, extra, players, score):
        moments.append(Moment(id=f"{type_}-{team}-{s}", type=type_, kind=kind, team=team, start=int(s), end=int(e),
                              t=round(s / fps, 2), dur=round((e - s + 1) / fps, 1), value=round(float(value), 1),
                              extra=extra, players=[p for p in players if isinstance(p, str)], score=round(float(score), 2)))

    for t in teams:
        other = "B" if t == "A" else "A"
        defending = np.array([p == other for p in poss_team])
        attacking = np.array([p == t for p in poss_team])

        m = defending & (depth[t] > th["long_block_m"])
        for s, e in _episodes(m, sec(th["long_block_s"]), gap):
            v = np.nanmax(depth[t][s:e + 1])
            add("bloque_largo", "fallo", t, s, e, v, {"umbral": th["long_block_m"]}, [], v / th["long_block_m"])

        # La línea y los centrales solo cuentan con el balón en la propia mitad (defensa posicional)
        sign = dirs[:, teams[t]]
        ball_g = np.where(sign > 0, bxy[:, 0], L - bxy[:, 0])
        own_half = ball_g < L / 2
        m = defending & own_half & (stagger[t] > th["stagger_m"])
        for s, e in _episodes(m, sec(th["stagger_s"]), gap):
            seg = stagger[t][s:e + 1]
            fpk = s + int(np.nanargmax(seg))
            add("linea_desalineada", "fallo", t, s, e, np.nanmax(seg), {"umbral": th["stagger_m"]},
                stag_who[t].get(fpk, []), np.nanmax(seg) / th["stagger_m"])

        m = defending & own_half & (cbgap[t] > th["cb_gap_m"])
        for s, e in _episodes(m, sec(th["cb_gap_s"]), gap):
            seg = cbgap[t][s:e + 1]
            fpk = s + int(np.nanargmax(seg))
            add("hueco_centrales", "fallo", t, s, e, np.nanmax(seg), {"umbral": th["cb_gap_m"]},
                cb_who[t].get(fpk, []), np.nanmax(seg) / th["cb_gap_m"])

        # más rivales que propios junto al balón en campo propio: defendiendo es inferioridad; con el balón (salida
        # bajo presión) es falta de apoyos. Son situaciones distintas y se nombran distinto.
        for kind_m, mask, zarr, zwho in (("inferioridad_balon", defending, zone[t], zone_who[t]),
                                         ("salida_sin_apoyos", attacking, zone_att[t], zone_att_who[t])):
            m = own_half & mask & (zarr >= th["zone_diff"])
            for s, e in _episodes(m, sec(th["zone_s"]), gap):
                seg = zarr[s:e + 1]
                fpk = s + int(np.nanargmax(seg))
                na, nd = zwho.get(fpk, (0, 0))
                add(kind_m, "fallo", t, s, e, np.nanmax(seg), {"atacantes": na, "defensores": nd,
                    "radio": th["zone_radius_m"]}, [], 1 + np.nanmax(seg) / 4)

        m = attacking & (width[t] < th["narrow_m"])
        for s, e in _episodes(m, sec(th["narrow_s"]), gap):
            v = np.nanmin(width[t][s:e + 1])
            add("ataque_estrecho", "fallo", t, s, e, v, {"umbral": th["narrow_m"]}, [], th["narrow_m"] / max(v, 1))

    # --- transiciones tras pérdida ---
    label_team = tracks.drop_duplicates("label").set_index("label")["team_label"].to_dict()
    label_role = tracks.drop_duplicates("label").set_index("label")["role"].to_dict()
    by_frame = dict(tuple(tracks.groupby("frame")))
    for e in events[events["type"] == "turnover"].itertuples():
        lost_team = label_team.get(e.from_label)
        if lost_team not in teams or label_role.get(e.from_label) == "goalkeeper":
            continue  # un saque largo del portero no es una pérdida que haya que presionar
        k = teams[lost_team]
        f0 = max(0, int(e.frame) - POSSESSION_MIN_FRAMES)
        # presión: compañeros del que pierde cerca del balón en los 3 s siguientes
        best, best_who, seen = 0, [], 0
        for f in range(f0, min(n, f0 + sec(th["press_window_s"]))):
            fr = by_frame.get(f)
            if fr is None or np.isnan(bxy[f, 0]):
                continue
            seen += 1
            mine = fr[(fr["team_label"] == lost_team) & fr["role"].isin(["player", "goalkeeper"])]
            d = np.hypot(mine["x"] - bxy[f, 0], mine["y"] - bxy[f, 1])
            close = mine[d < th["press_radius_m"]]
            if len(close) > best:
                best, best_who = len(close), close["label"].tolist()
        if seen >= sec(1.0):
            end = min(n - 1, f0 + sec(th["press_window_s"]))
            if best <= 1:
                add("sin_presion", "fallo", lost_team, f0, end, best, {"radio": th["press_radius_m"],
                    "ventana": th["press_window_s"], "pierde": e.from_label}, [e.from_label], 1.5 - best * 0.3)
            elif best >= 3:
                add("presion_inmediata", "acierto", lost_team, f0, end, best, {"radio": th["press_radius_m"],
                    "ventana": th["press_window_s"], "pierde": e.from_label}, best_who, best / 3)

        # repliegue: tiempo hasta tener N jugadores de campo por detrás del balón
        t_rec, visible = None, 0
        for f in range(f0, min(n, f0 + sec(th["recovery_window_s"]))):
            fr = by_frame.get(f)
            if fr is None or np.isnan(bxy[f, 0]):
                continue
            mine = fr[(fr["team_label"] == lost_team) & (fr["role"] == "player")]
            if len(mine) < th["min_visible"]:
                continue
            visible += 1
            sign = dirs[f, k]
            g = mine["x"].to_numpy() if sign > 0 else L - mine["x"].to_numpy()
            gb = bxy[f, 0] if sign > 0 else L - bxy[f, 0]
            if (g < gb).sum() >= th["recovery_players"]:
                t_rec = (f - f0) / fps
                break
        if visible >= sec(2.0) and (t_rec is None or t_rec > th["recovery_slow_s"]):
            v = t_rec if t_rec is not None else th["recovery_window_s"]
            add("repliegue_lento", "fallo", lost_team, f0, min(n - 1, f0 + int(v * fps)), v,
                {"jugadores": th["recovery_players"], "logrado": t_rec is not None,
                 "ventana": th["recovery_window_s"], "pierde": e.from_label}, [e.from_label], v / th["recovery_slow_s"])

    moments.sort(key=lambda m: m.start)
    return [asdict(m) for m in moments]
