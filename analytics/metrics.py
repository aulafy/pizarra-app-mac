"""Etapa 2: detecciones -> trayectorias suavizadas, métricas físicas, forma de equipo,
posesión y pases.

Umbrales (los mismos que la demo de Bibek / convención habitual):
  alta intensidad >= 19.8 km/h, sprint >= 25.2 km/h durante >= 1 s.
Posesión: jugador más cercano al balón a < 1.5 m durante >= 3 frames seguidos.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from .suavizado import anota, suaviza
from .pipeline import GOALKEEPER, PLAYER, REFEREE, ROLE_NAMES

HI_KMH = 19.8
SPRINT_KMH = 25.2
SPRINT_MIN_S = 1.0
MAX_KMH = 38.0           # por encima = ruido de homografía/ID, no se cuenta
MIN_TRACK_FRAMES = 10
GK_WINDOW = 7500          # ±5 min a 25 fps alrededor del centro del tramo del portero
MAX_GAP_FRAMES = 5       # huecos breves para suavizado, siempre marcados como estimados
EST_GAP_S = 6.0          # huecos hasta esto: posición estimada (marcada, no cuenta en métricas)
SPEED_EDGE_S = 0.4       # en los extremos de cada tramo seguido la velocidad no es fiable (el suavizado no tiene datos a
                         # un lado y la derivada se dispara): ahí no se cuenta. En tramos cortos pesaba mucho (amateur).
BALL_GAP_FRAMES = 12
POSSESSION_EVIDENCE_S = .75  # máximo sin proximidad medida al poseedor
POSSESSION_MARGIN_M = .35   # diferencias menores entre candidatos son ambiguas
POSSESSION_M = 1.5
POSSESSION_MIN_FRAMES = 3
STATIC_OBJ_S = 8.0       # objeto fijo: ≥ 8 s quieto en total…
STATIC_OBJ_MINUTES = 3   # …repartidos en ≥ 3 minutos distintos
POSSESSION_HOLD_S = 3.0  # balón visto sin nadie cerca más de esto: la posesión pasa a "sin dueño"
POSSESSION_FREE_M = 5.0  # balón "suelto": nadie a menos de esto
POSSESSION_BLIND_S = 15.0  # sin ver el balón más de esto: "sin dueño" (antes se arrastraba indefinidamente)
MAX_PASS_GAP_S = 4.0
MAX_PASS_MS = 35.0       # ni el pase más fuerte va más rápido de media
MIN_PASS_M = 2.0         # un pase mueve el balón al menos esto (si no, es el balón entre dos compañeros pegados); con 3 m, la escala corta de la calibración tiraba pases reales de 5-6 m (gemelo, 4,2 s)


def canonical_orientation(homs, meta, pitch):
    """El campo es simétrico por un giro de 180°: con solo líneas, el modelo de puntos a veces devuelve el campo al
    revés (las líneas casan igual y el filtro lo acepta), y todos los jugadores aparecen en el otro extremo. La cámara
    no cambia de banda durante el partido: los fotogramas cuya banda cercana no coincide con la de la mayoría se
    giran 180° (x → L − x, y → W − y). Devuelve (homs corregidas, cuántos se giraron)."""
    cols = [f"h{i}" for i in range(9)]
    if homs is None or not len(homs) or not all(c in homs.columns for c in cols):
        return homs, 0
    w, h = float(meta.get("width", 1920)), float(meta.get("height", 1080))
    H = homs[cols].to_numpy(float).reshape(-1, 3, 3)
    P = np.array([[w / 2, h * 0.65, 1.0], [w / 2, h * 0.92, 1.0]])
    q = np.einsum("nij,kj->nki", H, P)
    q = q[..., :2] / q[..., 2:3]
    dy = q[:, 1, 1] - q[:, 0, 1]                        # hacia la cámara, en metros a lo ancho
    ok = np.isfinite(dy) & (np.abs(dy) > 1e-6)
    if ok.sum() < 10:
        return homs, 0
    major = np.sign(np.median(np.sign(dy[ok])))
    flip = ok & (np.sign(dy) != major)
    if not flip.any():
        return homs, 0
    R = np.array([[-1.0, 0, pitch.length], [0, -1.0, pitch.width], [0, 0, 1.0]])
    Hf = np.einsum("ij,njk->nik", R, H[flip])
    homs = homs.copy()
    homs.loc[homs.index[flip], cols] = Hf.reshape(-1, 9)
    return homs, int(flip.sum())


def smooth_homographies(homs: pd.DataFrame, meta: dict) -> dict[int, np.ndarray]:
    """Suavizado offline (centrado, sin retraso) de la homografía por segmento de cámara.

    Se proyectan 4 puntos fijos de la imagen al campo con la H cruda de cada frame,
    se filtran sus trayectorias (mediana para outliers + Savitzky-Golay) y se
    recalcula H a partir de los 4 puntos suavizados.
    """
    w, h, fps = meta["width"], meta["height"], meta["fps"]
    img_pts = np.float32([[0.1 * w, 0.35 * h], [0.9 * w, 0.35 * h],
                          [0.1 * w, 0.95 * h], [0.9 * w, 0.95 * h]])
    out: dict[int, np.ndarray] = {}
    win = int(round(fps * 0.8)) | 1
    for _, seg in homs.groupby("segment"):
        seg = seg.sort_values("frame")
        proj = []
        for _, r in seg.iterrows():
            H = r[[f"h{i}" for i in range(9)]].to_numpy(dtype=np.float64).reshape(3, 3)
            proj.append(cv2.perspectiveTransform(img_pts.reshape(-1, 1, 2), H).reshape(-1))
        df = pd.DataFrame(proj, index=seg["frame"].to_numpy())
        full = np.arange(df.index.min(), df.index.max() + 1)
        df = df.reindex(full).interpolate(limit_area="inside")
        df = df.rolling(5, center=True, min_periods=1).median()
        if len(df) >= win:
            df = df.apply(lambda c: savgol_filter(c, win, 2))
        for f, row in df.iterrows():
            out[int(f)] = cv2.getPerspectiveTransform(img_pts, row.to_numpy(np.float32).reshape(4, 2))
    return out


PICK_LINES_TOL = 0.08   # la estabilizada puede encajar algo peor con las líneas si a cambio no "resbala"


def _pick_smoothing(H_flow: dict, H_sg: dict, meta: dict, pitch, n: int = 24, flow: dict | None = None) -> tuple[str, dict]:
    """Compara las dos calibraciones con las líneas del césped en n fotogramas repartidos (calib_check.score_frame) y,
    con el movimiento de cámara medido, cuánto "resbalan" (stabilize.drift: velocidad aparente de un punto fijo).

    Encajar con las líneas en fotogramas sueltos no basta: una calibración que tiembla de un fotograma a otro puede
    encajar bien en cada uno y aun así sumar decenas de km/h falsos a cada jugador (vídeo amateur con savgol)."""
    video = meta.get("video_path")
    if len(H_flow) < 0.95 * len(H_sg):                    # la estabilizada deja huecos: no vale
        return "savgol", dict(coverage_flow=len(H_flow), coverage_savgol=len(H_sg))
    slip = {}
    if flow is not None:
        from .stabilize import drift
        for name, H in (("camera_flow", H_flow), ("savgol", H_sg)):
            v = np.array(list(drift(H, flow, meta).values()))
            slip[name] = round(float(np.median(v)), 2) if len(v) else None
    common = sorted(set(H_flow) & set(H_sg))
    if not video or len(common) < n:
        return "camera_flow", {}
    from .calib_check import score_frame
    from . import refine
    refine.use_pitch(pitch)
    cap = cv2.VideoCapture(str(video))
    a, b = [], []
    for f in common[:: max(1, len(common) // n)][:n]:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
        ok, img = cap.read()
        if not ok:
            continue
        s1, s2 = score_frame(img, H_flow[f], pitch), score_frame(img, H_sg[f], pitch)
        if s1 is not None and s2 is not None:
            a.append(s1); b.append(s2)
    if len(a) < n // 2:
        return "camera_flow", {}
    sc = dict(camera_flow=round(float(np.median(a)), 3), savgol=round(float(np.median(b)), 3), frames=len(a))
    if slip:
        sc["slip_kmh"] = slip
    steadier = slip.get("camera_flow") is not None and slip.get("savgol") is not None and slip["camera_flow"] < slip["savgol"]
    tol = PICK_LINES_TOL if steadier else 0.005
    return ("camera_flow" if sc["camera_flow"] >= sc["savgol"] - tol else "savgol"), sc


def reproject(df: pd.DataFrame, Hs: dict[int, np.ndarray], xcol: str, ycol: str, recta=None) -> pd.DataFrame:
    """`recta`: función que quita a los píxeles la curvatura de la lente antes de aplicar la homografía."""
    df = df.copy()
    xs, ys = np.full(len(df), np.nan), np.full(len(df), np.nan)
    for f, idx in df.groupby("frame").indices.items():
        H = Hs.get(int(f))
        if H is None:
            continue
        pts = df[[xcol, ycol]].to_numpy(np.float32)[idx]
        pts = (pts if recta is None else recta(pts).astype(np.float32)).reshape(-1, 1, 2)
        p = cv2.perspectiveTransform(pts, H).reshape(-1, 2)
        xs[idx], ys[idx] = p[:, 0], p[:, 1]
    df["x"], df["y"] = xs, ys
    return df


OUTSIDE_M = 1.0             # mediana de la posición a más de esto por fuera de las líneas = no está jugando
BANDA_M = 1.5               # pegado a la banda: el 90 % del tiempo a menos de esto
BANDA_LENTO = ((4.0, 0.25), (10.0, 0.45))      # (segundos a la vista, m/s): quien saca de banda se queda quieto unos segundos, a unos 0,3
ESQUINA_M = 3.0             # menos ahí: puede ser quien saca el córner


def parados_en_banda(dets: pd.DataFrame, fps: float, length: float, width: float) -> set:
    """Tracks de quien mira el partido desde la banda (público, técnicos, suplentes): siempre pegado a la línea y casi sin moverse.
    Un extremo también pisa la línea, pero corre por ella o entra. Cuenta solo el tiempo a la vista, y el camino, no la distancia
    entre extremos: un track unido con un hueco, o que va y viene, no está parado."""
    d = dets.dropna(subset=["x", "y"])
    if d.empty:
        return set()
    paso = float(np.median(np.diff(np.unique(d["frame"])))) if d["frame"].nunique() > 1 else 1.0
    d = d.assign(banda=np.minimum(d["y"], width - d["y"]), seg=(d["frame"] // fps).astype(int))
    g = d.groupby("track_id")
    visto = g["frame"].nunique() * paso / fps
    s = d.groupby(["track_id", "seg"])["x"].median().reset_index()                # una posición por segundo: sin el temblor de la caja
    seguidos = s.groupby("track_id")["seg"].diff() == 1
    vel = s.groupby("track_id")["x"].diff().abs()[seguidos].groupby(s["track_id"][seguidos]).mean().reindex(visto.index)
    lento = np.logical_or.reduce([(visto >= t) & (vel < v) for t, v in BANDA_LENTO])
    si = lento & (g["banda"].quantile(.9) < BANDA_M) & g["x"].median().between(ESQUINA_M, length - ESQUINA_M)
    return set(si.index[si])


def assign_roles_and_teams(dets: pd.DataFrame, half_x: float = 52.5, length: float | None = None,
                           width: float | None = None, colors: dict | None = None,
                           report: dict | None = None, fps: float | None = None) -> pd.DataFrame:
    """Un rol y un equipo por track (votación sobre todos sus frames)."""
    g = dets.groupby("track_id")
    info = pd.DataFrame({
        "role_cls": g["cls"].agg(lambda c: c.value_counts().idxmax()),
        "team": g["team_vote"].first(),
        "frames": g.size(),
        "mean_x": g["x"].mean(),
    })
    info = info[info["frames"] >= MIN_TRACK_FRAMES]
    # suplentes calentando junto a la banda, asistentes, recogepelotas: la mayor parte del tiempo fuera de las líneas
    # (un jugador sale a ratos —un saque de banda, una carrera—, pero su posición mediana está dentro)
    if length and width:
        x, y = dets["x"].to_numpy(float), dets["y"].to_numpy(float)
        out = pd.Series(np.maximum.reduce([-x, x - length, -y, y - width]), index=dets.index)
        med_out = out.groupby(dets["track_id"]).median().reindex(info.index)
        outside = (med_out > OUTSIDE_M) & info["role_cls"].isin([PLAYER, GOALKEEPER])
        info = info[~outside.fillna(False)]
    if colors:                                           # árbitros falsos: color de camiseta (analytics/arbitros.py)
        from .arbitros import check_referees
        cls = dets.groupby("track_id")["cls"]
        new, rep = check_referees(info["role_cls"].to_dict(), {int(k): v for k, v in colors.items()},
                                  cls.apply(lambda c: (c == REFEREE).mean()).to_dict(),
                                  cls.apply(lambda c: (c == GOALKEEPER).mean()).to_dict(),
                                  info["frames"].to_dict(), info["team"].to_dict(), REFEREE, PLAYER, GOALKEEPER)
        drop = [t for t, r in new.items() if r is None]
        for t, r in new.items():
            if r is not None:
                info.loc[t, "role_cls"] = r
        info = info.drop(index=drop)
        if report is not None:
            report.update(rep)
    if length and width and fps:                         # después de los árbitros: un «árbitro» de la banda pudo pasar a jugador
        info = info[~(info.index.isin(parados_en_banda(dets, fps, length, width)) & (info["role_cls"] == PLAYER))].copy()
    info.loc[info["role_cls"] == REFEREE, "team"] = np.nan

    # Porteros: su camiseta no se parece a la de su equipo, así que el equipo se decide por posición: es del equipo que
    # DEFIENDE la portería en la que está. Qué equipo defiende cada lado se mide con la posición media de sus jugadores
    # de campo en ±GK_WINDOW fotogramas (unos minutos: una sola jugada engaña, porque al atacar los delanteros rivales
    # están más cerca del portero que sus defensas; con el cambio de campo del descanso no vale todo el partido).
    pl = dets[dets["track_id"].isin(info.index[info["role_cls"] == PLAYER])].copy()
    pl["team"] = pl["track_id"].map(info["team"])
    pl = pl.dropna(subset=["team", "x"])
    for tid, row in info[info["role_cls"] == GOALKEEPER].iterrows():
        gk_rows = dets[dets["track_id"] == tid].dropna(subset=["x"])
        if gk_rows.empty:
            continue
        fm = gk_rows["frame"].median()                   # centro: un tramo largo podría cruzar el descanso
        near = pl[(pl["frame"] >= fm - GK_WINDOW) & (pl["frame"] <= fm + GK_WINDOW)]
        cen = near.groupby("team")["x"].mean()
        if len(cen) == 2:
            deeper_left = cen.idxmin()                       # el equipo que defiende x=0
            left = gk_rows["x"].median() < half_x
            info.loc[tid, "team"] = deeper_left if left else cen.idxmax()

    info["role"] = info["role_cls"].map(ROLE_NAMES)
    info["team_label"] = info["team"].map({0: "A", 1: "B"})
    # Etiqueta legible tipo "A07" / "REF2", numerada por orden de aparición
    first = g["frame"].min().reindex(info.index)
    info = info.assign(first_frame=first).sort_values("first_frame")
    counters: dict[str, int] = {}
    labels = []
    for _, r in info.iterrows():
        key = "REF" if r["role"] == "referee" else (r["team_label"] if isinstance(r["team_label"], str) else "?")
        counters[key] = counters.get(key, 0) + 1
        n = counters[key]
        labels.append(f"REF{n if n > 1 else ''}" if key == "REF" else
                      f"{key}{'GK' if r['role'] == 'goalkeeper' else ''}{n:02d}")
    info["label"] = labels
    return info


def _fill_pairs(coords: pd.DataFrame, limit: int) -> pd.DataFrame:
    """Interpola pares completos solo si todo el hueco cabe entre dos observaciones."""
    values = coords.to_numpy(dtype=float, copy=True)
    observed = np.isfinite(values).all(axis=1)
    values[~observed] = np.nan
    anchors = np.flatnonzero(observed)
    lengths = np.diff(anchors) - 1
    for i in np.flatnonzero((lengths > 0) & (lengths <= limit)):
        start, end = anchors[i:i+2]
        values[start+1:end] = np.linspace(values[start], values[end], end - start + 1)[1:-1]
    return pd.DataFrame(values, index=coords.index, columns=coords.columns)


def _missed(observed: np.ndarray, stride: int) -> np.ndarray:
    """Fotogramas donde falta de verdad la observación. Con `stride`=2 se analiza uno de cada dos: el de en medio, entre
    dos vistos seguidos, no es un hueco. Contarlo como estimado dejaba a cero velocidad, distancia y posesión."""
    miss = ~observed
    if stride > 1:
        seen = np.flatnonzero(observed)
        for a, b in zip(seen[:-1], seen[1:]):
            if 1 < b - a <= stride:
                miss[a + 1:b] = False
    return miss


def smooth_track(df: pd.DataFrame, fps: float, stride: int = 1) -> pd.DataFrame:
    """Rellena huecos cortos, suaviza x/y y calcula velocidad (km/h). `stride`: se analizó 1 de cada N fotogramas."""
    df = df.sort_values("frame")
    full = pd.DataFrame({"frame": np.arange(df["frame"].min(), df["frame"].max() + 1)})
    cov = [c for c in ("cxx", "cyy", "cxy") if c in df]      # incertidumbre de cada posición (analytics/suavizado.py)
    df = full.merge(df.drop_duplicates("frame")[["frame", "x", "y", *cov]], on="frame", how="left")
    df["estimated"] = _missed(np.isfinite(df[["x", "y"]].to_numpy(float)).all(axis=1), stride)
    df[["x", "y"]] = _fill_pairs(df[["x", "y"]], MAX_GAP_FRAMES)
    df = df.dropna(subset=["x", "y"])
    if df.empty:
        return df.assign(speed_kmh=[])

    out = []
    # Segmentos contiguos (sin huecos)
    seg = (df["frame"].diff() != 1).cumsum()
    win = max(5, int(round(fps * 1.0)) | 1)  # ~1 s, impar (similar al filtrado de los GPS)
    for _, s in df.groupby(seg):
        s = s.copy()
        if cov and s["cxx"].notna().sum() >= 2:
            seen = s["cxx"].notna().to_numpy()               # lo rellenado no es una observación
            s[["x", "y"]] = suaviza(np.where(seen[:, None], s[["x", "y"]].to_numpy(float), np.nan), s[cov].to_numpy(float), fps)
        elif len(s) >= win:
            s["x"] = savgol_filter(s["x"], win, 2)
            s["y"] = savgol_filter(s["y"], win, 2)
        if len(s) >= 2:
            vx = np.gradient(s["x"].to_numpy()) * fps
            vy = np.gradient(s["y"].to_numpy()) * fps
            sp = np.hypot(vx, vy) * 3.6
            e = int(round(SPEED_EDGE_S * fps))
            if e:
                if len(sp) > 2 * e:
                    sp[:e] = np.nan; sp[-e:] = np.nan
                else:
                    sp[:] = np.nan
            s["speed_kmh"] = sp
        else:
            s["speed_kmh"] = np.nan
        out.append(s)
    df = pd.concat(out).drop(columns=cov)
    df.loc[df["speed_kmh"] > MAX_KMH, "speed_kmh"] = np.nan
    # El paso hasta la primera observación tras el hueco también parte de una estimación.
    df.loc[df["estimated"] | df["estimated"].shift(fill_value=False), "speed_kmh"] = np.nan
    # Huecos de hasta EST_GAP_S dentro del mismo jugador (tapado o fuera de plano): posición estimada
    # por interpolación entre la última y la siguiente vez que se le vio. Se marca como estimada y no
    # cuenta para velocidad, distancia, posesión ni forma del equipo.
    full = pd.DataFrame({"frame": np.arange(df["frame"].min(), df["frame"].max() + 1)})
    f2 = full.merge(df, on="frame", how="left")
    gap = f2["x"].isna()
    if gap.any():
        f2[["x", "y"]] = _fill_pairs(f2[["x", "y"]], int(EST_GAP_S * fps))
        filled = gap & f2["x"].notna()
        f2.loc[filled, "estimated"] = True
        f2.loc[filled, "speed_kmh"] = np.nan
        df = f2.dropna(subset=["x", "y"])
        df["estimated"] = df["estimated"].astype(bool)
    return df


def player_physical(tr: pd.DataFrame, fps: float, hi_kmh: float = HI_KMH, sprint_kmh: float = SPRINT_KMH) -> dict:
    tr = tr.sort_values("frame")
    step = np.hypot(tr["x"].diff(), tr["y"].diff())
    contiguous = tr["frame"].diff() == 1
    valid = contiguous & tr["speed_kmh"].notna()
    step = step.where(valid, 0.0)
    speed = tr["speed_kmh"]
    hi = step.where(speed >= hi_kmh, 0.0).sum()

    sprinting = (speed >= sprint_kmh).astype(int).to_numpy()
    runs, n = 0, 0
    for v in np.append(sprinting, 0):
        if v:
            n += 1
        else:
            runs += n >= SPRINT_MIN_S * fps
            n = 0
    seconds = (len(tr) - int(tr["estimated"].sum() if "estimated" in tr else 0)) / fps   # solo tiempo medido
    run_s = float(valid.sum()) / fps                     # tiempo con velocidad fiable: base de m/min
    dist = float(step.sum())
    # Velocidad punta robusta: máximo de la media móvil de 1 s (convención GPS)
    speed = speed.rolling(int(fps), center=True, min_periods=int(fps)).mean()
    return dict(seconds_tracked=round(seconds, 1), distance_m=round(dist, 1),
                seconds_speed=round(run_s, 1),
                m_per_min=round(dist / run_s * 60, 1) if run_s > 0 else np.nan,
                high_intensity_m=round(float(hi), 1), sprints=int(runs),
                top_speed_kmh=round(float(np.nanmax(speed)), 1) if speed.notna().any() else np.nan)


def team_shape(tracks: pd.DataFrame) -> pd.DataFrame:
    """Anchura (eje y, banda a banda) y profundidad (eje x) por frame y equipo, sin porteros."""
    out = tracks[(tracks["role"] == "player") & tracks["team_label"].notna() & ~tracks.get("estimated", False)]
    g = out.groupby(["frame", "team_label"])
    shape = pd.DataFrame({
        "width_m": g["y"].max() - g["y"].min(),
        "depth_m": g["x"].max() - g["x"].min(),
        "players": g.size(),
    }).reset_index()
    return shape[shape["players"] >= 3]


BALL_MAX_MS = 35.0        # m/s: un disparo muy fuerte; por encima, la detección no es el balón
BALL_CONFIRM = 3          # detecciones seguidas y coherentes en otro sitio = el balón está de verdad allí


def _px_speed_filter(b: pd.DataFrame, fps: float, width: float) -> np.ndarray:
    """Como clean_ball pero en píxeles (sin calibración): ~35 m/s con ~60 m de campo a lo ancho ≈ 0,6 anchos/s."""
    orig = b.index; b = b.sort_values("frame"); fr, xs, ys = (b[c].to_numpy(float) for c in ("frame", "x_px", "y_px"))
    lim = lambda i, j: np.hypot(xs[i] - xs[j], ys[i] - ys[j]) <= 0.02 * width + 0.6 * width * abs(fr[i] - fr[j]) / fps  # noqa: E731
    keep = np.zeros(len(b), bool); anchor, cand = None, []
    for i in range(len(b)):
        if anchor is None or fr[i] - fr[anchor] > fps or lim(i, anchor):
            keep[i] = True; anchor = i; cand = []
            continue
        cand = [c for c in cand if lim(i, c)] + [i]
        if len(cand) >= BALL_CONFIRM:
            keep[cand] = True; anchor = i; cand = []
    v = b[["x_px", "y_px"]].to_numpy(float, copy=True); v[~keep] = np.nan
    return pd.DataFrame(v, index=b.index).loc[orig].to_numpy()


def clean_ball(ball: pd.DataFrame, fps: float, pitch=None, width: float = 1920.0) -> pd.DataFrame:
    """Quita detecciones de balón físicamente imposibles (cabezas, botas, líneas...). Medido en un partido completo:
    el 23 % de los pasos entre detecciones implicaba más de 40 m/s. Se acepta una detección si es compatible con la
    última buena (≤ BALL_MAX_MS, con 2 m de margen); si no, se guarda como candidata y, si BALL_CONFIRM candidatas
    seguidas son coherentes entre sí, el balón ha ido allí (pase largo no visto) y se aceptan."""
    b = ball.dropna(subset=["x", "y"]).sort_values("frame")
    if b.empty:
        return ball
    b, hot = _drop_static_objects(b, fps, pitch)
    keep = np.zeros(len(b), bool)
    fr, xs, ys = b["frame"].to_numpy(), b["x"].to_numpy(), b["y"].to_numpy()
    anchor, cand = None, []
    ok_speed = lambda i, j: np.hypot(xs[i] - xs[j], ys[i] - ys[j]) <= 2.0 + BALL_MAX_MS * abs(fr[i] - fr[j]) / fps  # noqa: E731
    for i in range(len(b)):
        if anchor is None or ok_speed(i, anchor):
            keep[i] = True; anchor = i; cand = []
            continue
        cand = [c for c in cand if ok_speed(i, c)] + [i]
        if len(cand) >= BALL_CONFIRM:
            keep[cand] = True; anchor = i; cand = []
    out = ball.copy()
    bad = b.index[~keep]
    out.loc[bad, ["x", "y"]] = np.nan
    if "x_px" in out:
        out.loc[bad, ["x_px", "y_px"]] = np.nan
    static = out.index.difference(b.index).intersection(ball.dropna(subset=["x", "y"]).index)
    out.loc[static, ["x", "y"]] = np.nan
    if "x_px" in out:
        out.loc[static, ["x_px", "y_px"]] = np.nan
        # fotogramas sin calibración: antes se perdía también la posición en la imagen (≈40 % de las detecciones
        # buenas en partidos amateur). Se conserva con el mismo filtro de velocidad, en píxeles.
        nocal = out.index[out["x"].isna() & out["x_px"].notna()].difference(bad).difference(static)
        out.loc[nocal, ["x_px", "y_px"]] = _px_speed_filter(out.loc[nocal, ["frame", "x_px", "y_px"]], fps, width)
    out.attrs["ball_rejected"] = float((~keep).mean())
    out.attrs["ball_static_objects"] = hot
    return out


def _drop_static_objects(b: pd.DataFrame, fps: float, pitch=None):
    """Objetos fijos que el detector confunde con el balón (balón de repuesto en la banda, botella junto al poste,
    la red): sitios donde una "detección de balón" se queda quieta ≥ 2 s una y otra vez, en minutos distintos.
    Se protegen los puntos donde un balón parado real se queda quieto (córners, centro, penaltis)."""
    fr, xs, ys = b["frame"].to_numpy(), b["x"].to_numpy(float), b["y"].to_numpy(float)
    static_s, minutes = {}, {}
    i = 0
    while i < len(fr):
        j = i
        while j + 1 < len(fr) and np.hypot(xs[j + 1] - xs[i], ys[j + 1] - ys[i]) < 0.8 and fr[j + 1] - fr[j] <= fps:
            j += 1
        dur = (fr[j] - fr[i]) / fps
        if dur >= 2.0:
            cell = (round(float(np.median(xs[i:j + 1]))), round(float(np.median(ys[i:j + 1]))))
            static_s[cell] = static_s.get(cell, 0) + dur
            minutes.setdefault(cell, set()).add(int(fr[i] // (60 * fps)))
        i = j + 1
    # celdas vecinas cuentan juntas (la calibración mueve un poco el objeto de un fotograma a otro)
    hot = []
    for c in static_s:
        tot = sum(v for k, v in static_s.items() if abs(k[0] - c[0]) <= 1 and abs(k[1] - c[1]) <= 1)
        mins = set().union(*[m for k, m in minutes.items() if abs(k[0] - c[0]) <= 1 and abs(k[1] - c[1]) <= 1])
        if tot >= STATIC_OBJ_S and len(mins) >= STATIC_OBJ_MINUTES and not _protected(*c, pitch=pitch):
            hot.append(c)
    if not hot:
        return b, []
    bad = np.zeros(len(b), bool)
    for cx, cy in hot:
        bad |= np.hypot(xs - cx, ys - cy) <= 1.2
    return b[~bad], [list(map(float, c)) for c in hot]


def _protected(x, y, pitch=None):
    from .profile import DEFAULT
    return any(np.hypot(x - sx, y - sy) <= 3.0 for sx, sy in (pitch or DEFAULT).spots())


def ball_track(ball: pd.DataFrame, n_frames: int, valid_frames: set[int] | None = None, cortes=()) -> pd.DataFrame:
    """`cortes`: fotogramas donde empieza otro plano; no se rellena de uno a otro."""
    full = pd.DataFrame({"frame": np.arange(n_frames)})
    b = full.merge(ball[["frame", "x", "y", "x_px", "y_px"]], on="frame", how="left")
    b["detected"] = np.isfinite(b[["x_px", "y_px"]]).all(axis=1)
    plano = np.searchsorted(np.sort(np.asarray(list(cortes), int)), b["frame"].to_numpy(), side="right")
    for i in b.groupby(plano).groups.values():
        b.loc[i, ["x_px", "y_px"]] = _fill_pairs(b.loc[i, ["x_px", "y_px"]], BALL_GAP_FRAMES)
    if valid_frames is None:
        for i in b.groupby(plano).groups.values():
            b.loc[i, ["x", "y"]] = _fill_pairs(b.loc[i, ["x", "y"]], BALL_GAP_FRAMES)
    else:
        valid = b["frame"].isin(valid_frames)
        b.loc[~valid, ["x", "y"]] = np.nan
        runs = (~valid).cumsum() * (plano.max() + 1 if len(plano) else 1) + plano
        for _, indices in b[valid].groupby(runs[valid]).groups.items():
            b.loc[indices, ["x", "y"]] = _fill_pairs(b.loc[indices, ["x", "y"]], BALL_GAP_FRAMES)
    return b


def possession(tracks: pd.DataFrame, ball: pd.DataFrame, fps: float, valid_frames: set[int] | None = None, *, review=None):
    """Devuelve (poseedor por frame, eventos)."""
    if valid_frames is not None and len(valid_frames):
        # huecos cortos sin calibración (un fotograma que el filtro rechaza) no cortan la posesión: si no, un solo
        # fotograma suelto entre el que pasa y el que recibe borraba el pase (gemelo con calibración exacta: 3 eventos)
        vf = np.array(sorted(valid_frames)); gaps = np.diff(vf)
        fill = [range(x + 1, x + g) for x, g in zip(vf[:-1], gaps) if 1 < g <= SHORT_INVALID_S * fps + 1]
        valid_frames = set(valid_frames).union(*map(set, fill)) if fill else valid_frames
    cand = tracks[tracks["role"].isin(["player", "goalkeeper"]) & tracks["team_label"].notna() & ~tracks.get("estimated", False)]
    merged = cand.merge(ball[["frame", "x", "y"]].rename(columns={"x": "bx", "y": "by"}), on="frame")
    merged["dist"] = np.hypot(merged["x"] - merged["bx"], merged["y"] - merged["by"])
    merged = merged.dropna(subset=["dist"])
    nearest = merged.loc[merged.groupby("frame")["dist"].idxmin()]
    nearest = nearest[nearest["dist"] < POSSESSION_M].set_index("frame")
    if BALL_CONTROL_MS:
        # el balón que pasa rápido junto a un jugador (pase largo, balón por el aire) no es suyo: para tenerlo, el
        # balón tiene que ir a velocidad de control (gemelo: un balón largo de 4 s daba 2 pases falsos)
        bs = ball.set_index("frame")[["x", "y"]].astype(float)
        sp = np.hypot(bs["x"].diff(), bs["y"].diff()) * fps / bs.index.to_series().diff().clip(lower=1)
        sp = sp.rolling(5, center=True, min_periods=2).median()
        fast = set(sp.index[sp > BALL_CONTROL_MS].tolist())
        nearest = nearest[~nearest.index.isin(fast)]

    frames = ball["frame"].to_numpy()
    raw = pd.Series(index=frames, dtype=object)
    raw.loc[nearest.index] = nearest["label"]

    # Cuando hay procedencia, la interpolación solo puede sostener una hipótesis breve.
    # Los datos antiguos sin columna detected conservan la política histórica.
    strict = "detected" in ball
    support = set()
    if strict:
        measured = set(ball.loc[ball.detected.eq(True), "frame"])
        # Una disputa entre dos jugadores casi equidistantes no confirma un nuevo dueño.
        ordered = merged.sort_values("dist").drop_duplicates(["frame","label"])
        second = ordered[ordered.groupby("frame").cumcount().eq(1)].set_index("frame")["dist"]
        margin = second.reindex(nearest.index) - nearest["dist"]
        ambiguous = margin.index[margin < POSSESSION_MARGIN_M]
        raw.loc[ambiguous] = None
        support = measured.intersection(nearest.index).difference(ambiguous)
    last_support = streak_support = None
    confirmed = pd.Series(index=frames, dtype=object)
    # Caducidad adicional para fuentes antiguas y balones sueltos.
    hold, blind = int(POSSESSION_HOLD_S * fps), int(POSSESSION_BLIND_S * fps)
    ball_seen = set(ball.loc[ball["x"].notna(), "frame"].to_numpy().tolist())
    # "balón suelto" = se ve y NADIE está a menos de POSSESSION_FREE_M (con 1,5 m, el error de calibración y la
    # conducción en carrera daban por suelto un balón que alguien llevaba)
    near_any = merged.groupby("frame")["dist"].min()
    loose = set(near_any.index[near_any > POSSESSION_FREE_M].tolist()) | (ball_seen - set(near_any.index.tolist()))
    current, streak_label, streak, free_run, blind_run = None, None, 0, 0, 0
    for f in frames:
        if valid_frames is not None and f not in valid_frames:
            current, streak_label, streak, free_run, blind_run = None, None, 0, 0, 0
            last_support = streak_support = None
            confirmed.loc[f] = None
            continue
        lab = raw.loc[f]
        if isinstance(lab, str):
            if lab != streak_label:
                streak_support = None
            if f in support:
                streak_support = f
                if current == lab:
                    last_support = f
            streak = streak + 1 if lab == streak_label else 1
            streak_label = lab
            if streak >= POSSESSION_MIN_FRAMES and (not strict or
                    (streak_support is not None and f-streak_support < POSSESSION_MIN_FRAMES)):
                current, last_support = lab, streak_support
            free_run = blind_run = 0
        else:
            streak_label, streak = None, 0
            if f in loose:
                free_run += 1; blind_run = 0
            elif f in ball_seen:
                blind_run = 0                            # se ve, con alguien cerca aunque no a 1,5 m: se mantiene
            else:
                blind_run += 1
        if current is not None and (free_run > hold or blind_run > blind):
            current = None
        if strict and (last_support is None or f-last_support > fps*POSSESSION_EVIDENCE_S):
            current = None
        confirmed.loc[f] = current

    label_team = cand.drop_duplicates("label").set_index("label")["team_label"].to_dict()
    # Un cambio de poseedor confirmado = pase (mismo equipo) o pérdida (otro equipo),
    # siempre que entre el último toque del anterior y la recepción no pasen > MAX_PASS_GAP_S.
    events, last_label, last_touch = [], None, {}
    receptions = {}
    for f in frames:
        if valid_frames is not None and f not in valid_frames:
            last_label, last_touch = None, {}
            continue
        if isinstance(raw.loc[f], str) and (not strict or f in support):
            last_touch[raw.loc[f]] = f
        lab = confirmed.loc[f]
        if lab is None:
            continue
        if last_label is not None and lab != last_label:
            gap = (f - last_touch.get(last_label, f)) / fps
            if gap <= MAX_PASS_GAP_S:
                kind = "pass" if label_team[lab] == label_team[last_label] else "turnover"
                receptions[f] = last_touch[lab]
                events.append(dict(frame=int(f), time_s=round(f / fps, 2), type=kind,
                                   from_label=last_label, to_label=lab,
                                   team=label_team[last_label], release_s=last_touch[last_label] / fps if last_label in last_touch else None))
        last_label = lab
    events = _merge_contested(events, label_team, fps, valid_frames)
    # "pase" en el que el balón casi no se mueve: dos compañeros pegados al balón y el más cercano cambia; no es un pase
    bxy = ball.set_index("frame")[["x", "y"]]
    # No basta con que los extremos sean plausibles. Comprobar el trayecto medido.
    if strict:
        obs = ball.loc[ball.detected.eq(True), ["frame","x","y"]].dropna()
        observed = obs.frame.to_numpy()
        delta = np.diff(observed)/fps
        distance = np.linalg.norm(np.diff(obs[["x","y"]].to_numpy(), axis=0), axis=1)
        # Tolerancia espacial para errores de proyección y balón elevado.
        jumps = distance > 5. + MAX_PASS_MS*delta
    kept = []
    for e in events:
        # Velocidad entre los dos contactos, sin sumar la espera de confirmación.
        f0 = round(e["release_s"] * fps)
        f1 = receptions[e["frame"]] if strict else e["frame"]
        if f1 <= f0:
            continue
        d = float(np.linalg.norm(bxy.loc[f1].to_numpy(float)-bxy.loc[f0].to_numpy(float)))
        if not np.isfinite(d) or (e["type"] == "pass" and d < MIN_PASS_M):
            continue
        if (strict or e["type"] == "pass") and d*fps > MAX_PASS_MS*(f1-f0):
            continue
        if strict:
            left, right = np.searchsorted(observed, [f0,f1])
            reason = ("salto" if jumps[left:right].any() else
                      "sin_balon" if (delta[left:right] > POSSESSION_EVIDENCE_S).any() else
                      "disputa" if e.get("contested") else None)
            if reason:
                if review is not None:
                    review.append(dict(e, reason=reason))
                continue
        kept.append(e)
    events = kept
    pos = pd.DataFrame({"frame": frames, "possessor": confirmed.values})
    pos["team"] = pos["possessor"].map(label_team)
    return pos, pd.DataFrame(events, columns=["frame", "time_s", "type", "from_label",
                                              "to_label", "team", "release_s"])


CONTESTED_S = 2.0          # el rival "la tiene" menos que esto y la recupera el mismo equipo = balón disputado

BALL_CONTROL_MS = 0.0      # por encima, el balón va de paso: nadie lo controla (0 = sin filtro)
SHORT_INVALID_S = 0.5      # huecos de calibración más cortos que esto no cortan la posesión

def _merge_contested(events: list[dict], label_team: dict, fps: float, valid_frames=None) -> list[dict]:
    """Un rival que se acerca al balón no lo controla: en un duelo o un rebote, el jugador más cercano cambia de
    equipo un instante y vuelve. Eso no son dos pérdidas. Pérdida A→B seguida de B→A en menos de CONTESTED_S (sin
    nada entre medias) = balón disputado: se quitan las dos y, si el balón pasó de un jugador de A a otro, queda
    como pase."""
    out, i = [], 0
    while i < len(events):
        e = events[i]
        if (e["type"] == "turnover" and i + 1 < len(events) and events[i + 1]["type"] == "turnover"
                and events[i + 1]["from_label"] == e["to_label"]
                and label_team.get(events[i + 1]["to_label"]) == label_team.get(e["from_label"])
                and events[i + 1]["frame"] - e["frame"] < CONTESTED_S * fps
                and (valid_frames is None or all(f in valid_frames for f in
                     range(e["frame"], events[i + 1]["frame"]+1)))):
            nxt = events[i + 1]
            if nxt["to_label"] != e["from_label"]:
                out.append(dict(frame=nxt["frame"], time_s=nxt["time_s"], type="pass", from_label=e["from_label"],
                                to_label=nxt["to_label"], team=e["team"], release_s=e.get("release_s"), contested=True))
            i += 2
            continue
        out.append(e)
        i += 1
    return out


class CalibrationNeeded(RuntimeError):
    """El vídeo se puede ver, pero sin calibración del campo no hay métricas: hay que calibrar a mano."""



def _is_broadcast(meta: dict, fps: float) -> bool:
    """Retransmisión de TV: muchos cortes de cámara (más de uno cada dos minutos), o marcada a mano."""
    mode = meta.get("broadcast_filter", "auto")
    if mode != "auto":
        return mode is True
    minutes = max(1e-6, meta.get("frames", 0) / max(fps, 1) / 60)
    return len(meta.get("camera_cuts") or []) / minutes > 0.5

def compute(dets: pd.DataFrame, ball_raw: pd.DataFrame, homs: pd.DataFrame | None,
            meta: dict) -> dict[str, pd.DataFrame | dict]:
    fps = meta["fps"]
    if dets.empty:
        raise CalibrationNeeded("No se han detectado jugadores suficientes para analizar el partido.")
    from . import partes
    from .profile import from_meta
    pitch = from_meta(meta)                              # medidas, formato y categoría del partido
    partes.poner(meta)
    if len(ball_raw):                                    # el balón de repuesto, el punto de penalti… (analytics/balon_quieto.py)
        from .balon_quieto import fondo, sobran
        _q = sobran(ball_raw, fondo(meta), fps, float(max(meta.get("width") or 1920, meta.get("height") or 0)),
                    bool(meta.get("ball_chosen")))
        meta["ball_still_pct"] = round(100 * float(_q.mean()), 1)
        ball_raw = ball_raw[~_q].reset_index(drop=True)
    Hs: dict[int, np.ndarray] = {}
    flow = None
    recta = Hs_exactas = None                            # lente curva (analytics/marcas.py): píxeles rectos y sus homografías
    if meta.get("fixed_camera"):
        # Cámara fija calibrada con modelo completo (distorsión incluida): misma cámara en todos los frames.
        from .fixedcal import FixedCamera
        cam = FixedCamera.from_dict(meta["fixed_camera"])
        dets = dets.copy(); ball_raw = ball_raw.copy()
        for df, xc, yc in ((dets, "foot_x_px", "foot_y_px"), (ball_raw, "x_px", "y_px")):
            ok = df[xc].notna() & df[yc].notna()
            xy = np.full((len(df), 2), np.nan)
            if ok.any():
                xy[ok.to_numpy()] = cam.image_to_field(df.loc[ok, [xc, yc]].to_numpy(float))
            df["x"], df["y"] = xy[:, 0], xy[:, 1]
        # Homografía equivalente (sin distorsión) para dibujar el campo en la web.
        Hu = np.linalg.inv(cam.H_undist); Hu /= Hu[2, 2]
        Hs = {int(f): Hu for f in range(int(meta["frames"]))}
        if meta.get("video_path") and meta.get("calib_gate", True):
            from .calib_gate import gate
            valid, gate_info = gate(Path(meta["video_path"]), Hs, pitch, fps, camera=cam)
            Hs = {f: H for f, H in Hs.items() if f in valid}
            meta["calibration_gate"] = gate_info
            for df in (dets, ball_raw):
                df.loc[~df["frame"].isin(valid), ["x", "y"]] = np.nan
    elif homs is not None and len(homs) and "source" in homs and (homs["source"] == "marcas").all():
        # analytics/marcas.py: ya resuelta con el movimiento y las líneas, y con hueco donde no se confirma. Suavizarla o
        # volver a filtrarla con la nota de líneas sueltas solo la empeora.
        Hs = {int(r[0]): np.array(r[1:], float).reshape(3, 3)
              for r in homs[["frame"] + [f"h{i}" for i in range(9)]].to_numpy()}
        meta["calibration_smoothing"] = "marcas"
        lente = (meta.get("calibration") or {}).get("lens")
        if lente:
            from .marcas import endereza_px, para_dibujar
            iw, ih = float(meta.get("width", 1920)), float(meta.get("height", 1080))
            recta, Hs_exactas = (lambda p: endereza_px(p, lente, iw, ih)), Hs
            Hs = para_dibujar(Hs, lente, iw, ih, pitch)      # lo que se dibuja y se comprueba va sobre el vídeo tal cual
        if meta.get("camera_flow"):
            from .stabilize import load as _load_flow
            flow = _load_flow(Path(meta["camera_flow"]))
        n_fr = max(1, int(meta.get("frames", len(Hs))))
        meta["calibration_gate"] = dict(checked=(meta.get("calibration") or {}).get("keyframes") or 0, source="marcas",
                                        valid_share=round(len(Hs) / n_fr, 3))
        for k in ("calibration_smoothing_scores", "calibration_anchors", "calibration_anchor_position", "camera_position",
                  "orientation_fixed"):
            meta.pop(k, None)
    elif homs is not None and len(homs):
        homs, n_flip = canonical_orientation(homs, meta, pitch)
        if n_flip:
            meta["orientation_fixed"] = int(n_flip)
        if meta.get("camera_flow"):
            from .stabilize import load as _load_flow, stabilize
            flow = _load_flow(Path(meta["camera_flow"]))
        # con el movimiento de cámara medido, cada calibración es el promedio de las de sus vecinos (±4 s) llevadas a
        # ese fotograma; sin él, suavizado de los puntos proyectados
        Hs = smooth_homographies(homs, meta)
        meta["calibration_smoothing"] = "savgol"
        if flow is not None and len(flow["frames"]):
            Hst = stabilize(homs, flow, meta)
            # anclas: solo las calibraciones crudas que encajan con las líneas, llevadas con el movimiento de cámara
            # (en el centro del campo el modelo de puntos falla mucho y la mediana de todas sale mala)
            if meta.get("video_path") and meta.get("anchor_quality", True):
                from .stabilize import ANCHOR_REACH_S, anchor_quality
                q = anchor_quality(Path(meta["video_path"]), homs, pitch, fps)
                if not _is_broadcast(meta, fps):
                    # cámara que no cambia de sitio: fuera las anclas que la ponen en otro sitio (calibración mala)
                    from .camera_pose import anchor_filter
                    q, ainfo = anchor_filter(homs, q, float(meta.get("width", 1920)), float(meta.get("height", 1080)),
                                             pitch)
                    if ainfo:
                        meta["calibration_anchor_position"] = ainfo
                n_good = sum(1 for v in q.values() if v >= 1.0)
                if n_good >= 20:
                    Hq = stabilize(homs, flow, meta, quality=q, reach_s=ANCHOR_REACH_S)
                    meta["calibration_anchors"] = dict(good=n_good, anchored_share=round(len(Hq) / max(1, len(Hst)), 3))
                    Hst = {**Hst, **Hq}                  # anclada donde la hay; si no, la de todas (el filtro decide)
            # se queda la que mejor encaja con las líneas reales en unos fotogramas de muestra (en retransmisión gana
            # casi siempre la estabilizada; con cámara de operador y zoom, a veces la otra)
            pick, sc = _pick_smoothing(Hst, Hs, meta, pitch, flow=flow)
            if pick == "camera_flow":
                Hs = Hst
            meta["calibration_smoothing"] = pick
            meta["calibration_smoothing_scores"] = sc
        # filtro por fotograma: donde la calibración no encaja con las líneas reales, no hay datos (mejor un hueco)
        if meta.get("video_path") and meta.get("calib_gate", True):
            from .calib_gate import gate
            valid, info = gate(Path(meta["video_path"]), Hs, pitch, fps)
            Hs = {f: H for f, H in Hs.items() if f in valid}
            meta["calibration_gate"] = info
        # la calibración debe poner la cámara donde está (fija: siempre en el mismo sitio; a pie: fuera del campo).
        # En retransmisión lo hace el filtro por planos de abajo (la cámara principal y las de las repeticiones)
        if meta.get("position_gate", True) and not _is_broadcast(meta, fps) and Hs:
            from .camera_pose import position_gate
            valid_p, pinfo = position_gate(Hs, float(meta.get("width", 1920)), float(meta.get("height", 1080)), pitch, fps)
            Hs = {f: H for f, H in Hs.items() if f in valid_p}
            meta["camera_position"] = pinfo
        # retransmisión de TV (muchos cortes de cámara): fuera primeros planos y repeticiones
        minutes = max(1e-6, meta.get("frames", 0) / max(fps, 1) / 60)
        cuts = len(meta.get("camera_cuts") or [])
        if meta.get("video_path") and _is_broadcast(meta, fps):
            from .broadcast import analyse
            valid_b, binfo = analyse(Path(meta["video_path"]), dets, fps, int(meta["frames"]), int(meta.get("height", 1080)))
            Hs = {f: H for f, H in Hs.items() if f in valid_b}
            # repeticiones desde otras cámaras: la cámara principal no cambia de sitio
            from .camera_pose import camera_center
            iw, ih = float(meta.get("width", 1920)), float(meta.get("height", 1080))
            step_c = max(1, int(fps / 2))
            keys = sorted(Hs)[::step_c]
            Cs = {f: camera_center(np.asarray(Hs[f], float), iw, ih, pitch.width) for f in keys}
            good_c = np.array([c for c in Cs.values() if c is not None])
            if len(good_c) >= 20:
                C0 = np.median(good_c, axis=0)
                # por plano (entre cortes): la cámara no cambia de sitio sin un corte, y la posición estimada en un
                # fotograma suelto es ruidosa (con zoom y pocas líneas sale a 20 m de la real). Se decide con la mediana
                # del plano; un fotograma suelto de 15 m quitaba el 30 % de un partido entero, jugadas de gol incluidas.
                cut_frames = np.array(sorted(int(c) for c in (meta.get("camera_cuts") or [])), int)
                shot = lambda f: int(np.searchsorted(cut_frames, f, side="right"))  # noqa: E731
                dist: dict = {}
                for f, c in Cs.items():
                    if c is not None:
                        dist.setdefault(shot(f), []).append(float(np.linalg.norm(c - C0)))
                ok_shot = {k for k, v in dist.items() if np.median(v) <= 15.0}
                keep = {f: shot(f) in ok_shot or shot(f) not in dist for f in Hs}
                other = 1 - np.mean(list(keep.values())) if keep else 0
                Hs = {f: H for f, H in Hs.items() if keep[f]}
                binfo = dict(binfo, main_camera=[round(float(v), 1) for v in C0], other_camera_share=round(float(other), 3))
            meta["broadcast"] = dict(binfo, cuts_per_min=round(cuts / minutes, 2))
    if not meta.get("fixed_camera") and homs is not None and len(homs):
        def exactas():
            return Hs if Hs_exactas is None else {f: H for f, H in Hs_exactas.items() if f in Hs}
        dets = reproject(dets, exactas(), "foot_x_px", "foot_y_px", recta)
        ball_raw = reproject(ball_raw, exactas(), "x_px", "y_px", recta)
        # los jugadores delatan calibraciones que encajan con las líneas pero están mal (issue #4): fuera esos fotogramas
        if meta.get("plausibility_gate", True) and Hs:
            from .calib_gate import plausibility
            bad, pinfo = plausibility(dets, Hs, pitch, fps, float(meta.get("width", 1920)))
            meta["calibration_plausibility"] = pinfo
            if bad:
                Hs = {f: H for f, H in Hs.items() if f not in bad}
                dets = reproject(dets, exactas(), "foot_x_px", "foot_y_px", recta)
                ball_raw = reproject(ball_raw, exactas(), "x_px", "y_px", recta)
    if Hs:
        # Fuera del campo con la calibración definitiva (público, banquillo) -> fuera
        off = (dets["x"] < -4) | (dets["x"] > pitch.length + 4) | (dets["y"] < -4) | (dets["y"] > pitch.width + 4)
        dets = dets[~off]
    meta["referee_check"] = {}
    info = assign_roles_and_teams(dets, half_x=pitch.half, length=pitch.length, width=pitch.width,
                                  colors=meta.get("track_lab"), report=meta["referee_check"], fps=fps)

    if Hs and {"foot_x_px", "foot_y_px"} <= set(dets.columns):
        meta["position_smoothing"] = 2                       # 2 = con la incertidumbre de cada píxel (analytics/suavizado.py)
        dets = anota(dets, Hs if recta is None else {f: H for f, H in Hs_exactas.items() if f in Hs}, float(meta.get("width") or 1920), recta)
    # Los suavizados e interpolaciones no pueden atravesar intervalos sin calibración.
    valid_frames = set(Hs)
    runs = {}
    for f in sorted(valid_frames):
        runs[f] = runs.get(f - 1, len(runs))
    # Velocidad solo donde la calibración no resbala respecto al movimiento de la cámara (stabilize.drift): ahí la
    # posición sirve (posesión, forma del equipo), pero el temblor sumaría km/h falsos a cada jugador.
    slipping: set[int] = set()
    if flow is not None and len(flow["frames"]) and not meta.get("fixed_camera"):
        from .stabilize import DRIFT_KMH, drift, slipping_frames
        dr = drift(Hs, flow, meta)
        slipping = slipping_frames(dr) & valid_frames
        meta["calibration_slip"] = dict(checked=len(dr), limit_kmh=DRIFT_KMH,
                                        slipping_share=round(len(slipping) / max(1, len(valid_frames)), 3),
                                        median_kmh=round(float(np.median(list(dr.values()))), 2) if dr else None)
    steady = valid_frames - slipping
    sruns = {}
    for f in sorted(steady):
        sruns[f] = sruns.get(f - 1, len(sruns))
    stride = max(1, int(meta.get("frame_stride") or 1))
    parts = []
    for tid, d in dets[dets["track_id"].isin(info.index)].groupby("track_id"):
        if d["x"].notna().sum() < MIN_TRACK_FRAMES:
            continue
        d = d[d["frame"].isin(valid_frames)].copy()
        d["_calib_run"] = d["frame"].map(runs)
        for _, section in d.groupby("_calib_run"):
            s = smooth_track(section, fps, stride)
            if slipping and s["frame"].isin(slipping).any():
                # velocidad recalculada por tramos firmes (sin cruzar los que resbalan); en los demás, sin velocidad
                sec = section[section["frame"].isin(steady)].copy()
                v = pd.Series(np.nan, index=pd.Index(s["frame"].to_numpy()).unique())   # puede haber frames repetidos
                if len(sec):
                    sec["_r"] = sec["frame"].map(sruns)
                    for _, sub in sec.groupby("_r"):
                        if len(sub) >= 2:
                            t2 = smooth_track(sub, fps, stride)
                            t2 = t2[~t2["estimated"]].drop_duplicates("frame")
                            v.update(pd.Series(t2["speed_kmh"].to_numpy(), index=t2["frame"].to_numpy()))
                s["speed_kmh"] = v.reindex(s["frame"].to_numpy()).to_numpy()
                s.loc[s["estimated"].astype(bool), "speed_kmh"] = np.nan
            s["track_id"] = tid
            parts.append(s)
    if not parts:
        raise CalibrationNeeded("No se ha podido situar a los jugadores en el campo: el campo no se reconoce en el "
                                "vídeo (líneas poco visibles, otro tipo de campo o cámara muy baja). Calibra el campo "
                                "a mano y vuelve a calcular.")
    tracks = pd.concat(parts, ignore_index=True)
    tracks = tracks.merge(info[["label", "role", "team_label"]], left_on="track_id", right_index=True)
    tracks["time_s"] = (tracks["frame"] / fps).round(3)

    rows = []
    for tid, tr in tracks.groupby("track_id"):
        r = info.loc[tid]
        rows.append(dict(track_id=tid, label=r["label"], team=r["team_label"], role=r["role"],
                         first_seen_s=round(r["first_frame"] / fps, 2), **player_physical(tr, fps, pitch.high_kmh, pitch.sprint_kmh)))
    players = pd.DataFrame(rows).sort_values(["team", "label"], na_position="last")

    shape = team_shape(tracks)
    ball_raw = clean_ball(ball_raw, fps, pitch, float(meta.get("width") or 1920))
    meta["ball_rejected_pct"] = round(100 * ball_raw.attrs.get("ball_rejected", 0.0), 1)
    ball = ball_track(ball_raw, meta["frames"], valid_frames=valid_frames, cortes=meta.get("camera_cuts") or [])
    from .ball_jumps import mask_jumps
    jumps = mask_jumps(ball, fps, valid_frames)
    meta["ball_jump_frames"] = sorted(jumps)
    # cobertura real del balón (sobre TODOS los fotogramas): medido vs. situado (medido + interpolado corto)
    meta["ball_measured_pct"] = round(min(100., 100 * float(ball["detected"].sum()) / max(1, -(-len(ball) // stride))), 1)
    meta["ball_located_pct"] = round(100 * float(ball["x"].notna().mean()), 1)
    meta["ball_static_objects"] = ball_raw.attrs.get("ball_static_objects", [])
    meta["possession_hold_s"] = POSSESSION_HOLD_S
    pending = []
    pos, events = possession(tracks, ball, fps, valid_frames=valid_frames - jumps, review=pending)
    meta["pending_events"] = pending

    meta["possession_evidence_s"] = POSSESSION_EVIDENCE_S
    meta["possession_margin_m"] = POSSESSION_MARGIN_M
    meta["possession_assigned_pct"] = round(100 * float(pos.team.notna().mean()), 1)
    # Toques y pases por jugador
    spells = pos.dropna(subset=["possessor"])
    touches = (spells["possessor"] != spells["possessor"].shift()).groupby(spells["possessor"]).sum()
    made = events[events["type"] == "pass"].groupby("from_label").size()
    lost = events[events["type"] == "turnover"].groupby("from_label").size()
    players["touches"] = players["label"].map(touches).fillna(0).astype(int)
    players["passes_completed"] = players["label"].map(made).fillna(0).astype(int)
    players["passes_attempted"] = players["passes_completed"] + players["label"].map(lost).fillna(0).astype(int)

    controlled = pos["team"].value_counts()
    tot = controlled.sum()
    team_summary = {}
    for t in ["A", "B"]:
        p = players[(players["team"] == t)]
        sh = shape[shape["team_label"] == t]
        team_summary[t] = dict(
            possession_pct=round(100 * controlled.get(t, 0) / tot, 1) if tot else None,
            distance_km=round(p["distance_m"].sum() / 1000, 2),
            speed_min=round(float(p["seconds_speed"].sum()) / 60, 1),      # minutos-jugador con velocidad fiable
            high_intensity_m=round(p["high_intensity_m"].sum(), 1),
            sprints=int(p["sprints"].sum()),
            passes=int((events["type"].eq("pass") & events["team"].eq(t)).sum()),
            turnovers=int((events["type"].eq("turnover") & events["team"].eq(t)).sum()),
            mean_width_m=round(sh["width_m"].mean(), 1) if len(sh) else None,
            mean_depth_m=round(sh["depth_m"].mean(), 1) if len(sh) else None,
            tracks=int(len(p)),
        )
    summary = dict(meta=meta, teams=team_summary,
                   thresholds=dict(high_intensity_kmh=pitch.high_kmh, sprint_kmh=pitch.sprint_kmh,
                                   sprint_min_s=SPRINT_MIN_S, possession_m=POSSESSION_M))
    return dict(H=Hs, dets=dets, tracks=tracks, players=players, team_shape=shape, ball=ball,
                possession=pos, events=events, summary=summary)
