"""Unión de tramos de seguimiento ("tracklet stitching") con compensación del movimiento de cámara.

ByteTrack pierde a un jugador cada pocos segundos (cruces, giros de cámara, salidas de plano) y le
da una etiqueta nueva. Como el análisis es offline, se puede mirar hacia delante y unir cada tramo
que termina con el que lo continúa:

- Posición: el último pie visto se lleva al fotograma donde empieza el candidato descontando el
  movimiento de la cámara (homografía de imagen acumulada, camera.npz).
- Física: un jugador no se desplaza más de V_MAX m/s; la escala píxeles/metro se estima con la
  altura de su caja (~1,8 m).
- Apariencia: histogramas de color de la parte de arriba (camiseta) y de abajo (pantalón, medias),
  y mismo equipo y rol.

Se aceptan las uniones más baratas primero (greedy), cada tramo con un solo sucesor y un solo
predecesor, y nunca dos tramos que coincidan en el tiempo dentro de la misma cadena.
"""
from __future__ import annotations

import cv2
import numpy as np
import pandas as pd

V_MAX = 8.0            # m/s
PLAYER_H = 1.8         # m, altura aproximada para estimar píxeles por metro
MAX_GAP_S = 6.0        # hueco máximo entre tramos para unirlos
AP_MIN = 0.62          # parecido mínimo de colores (Bhattacharyya) para unir
MIN_FRAMES = 3         # tramos más cortos se ignoran (ruido)
COST_MAX = 1.15        # umbral de coste para aceptar una unión
SIG_W = 10.0           # peso de la huella SigLIP en el coste (por unidad de similitud)
SIG_MID = 0.944        # similitud que no suma ni resta


def _hist(crop: np.ndarray) -> np.ndarray:
    """Color de camiseta (arriba) y pantalón/medias (abajo): tono x saturación x brillo, sin césped.
    La saturación es lo que separa el blanco del amarillo."""
    h = crop.shape[0]
    if h < 8 or crop.shape[1] < 4:
        return np.zeros(2 * 8 * 4 * 4, np.float32)
    out = []
    for part in (crop[int(h * 0.15):int(h * 0.5)], crop[int(h * 0.5):int(h * 0.95)]):
        hsv = cv2.cvtColor(part, cv2.COLOR_BGR2HSV)
        mask = ~((hsv[..., 0] >= 30) & (hsv[..., 0] <= 90) & (hsv[..., 1] > 60))
        hh = cv2.calcHist([hsv], [0, 1, 2], mask.astype(np.uint8), [8, 4, 4], [0, 180, 0, 256, 0, 256]).ravel()
        out.append(hh / (hh.sum() + 1e-6))
    return np.concatenate(out).astype(np.float32)


def sample_colors(video: str, dets: pd.DataFrame, step: int = 3) -> pd.DataFrame:
    """Histograma de color de cada detección cada `step` fotogramas (una sola pasada por el vídeo)."""
    by_f = {f: g for f, g in dets[dets["frame"] % step == 0].groupby("frame")}
    rows, cap, f = [], cv2.VideoCapture(video), 0
    last = max(by_f) if by_f else -1
    while f <= last:
        ok, img = cap.read()
        if not ok:
            break
        g = by_f.get(f)
        if g is not None:
            for r in g.itertuples():
                crop = img[max(0, int(r.y1)):int(r.y2), max(0, int(r.x1)):int(r.x2)]
                rows.append((f, r.track_id, _hist(crop)))
        f += 1
    cap.release()
    return pd.DataFrame(rows, columns=["frame", "track_id", "hist"])


def split_switches(dets: pd.DataFrame, colors: pd.DataFrame, win: int = 5, thr: float = 0.55) -> pd.DataFrame:
    """Corta un tramo donde el color cambia de golpe: ByteTrack intercambió jugadores en un cruce."""
    dets = dets.copy()
    next_id = int(dets["track_id"].max()) + 1
    cuts = 0
    for tid, c in colors.sort_values("frame").groupby("track_id"):
        if len(c) < 2 * win:
            continue
        H = np.stack(c["hist"].to_numpy()); F = c["frame"].to_numpy()
        i = win
        while i <= len(H) - win:
            a, b = H[i - win:i].mean(0), H[i:i + win].mean(0)
            if _sim(a, b) < thr:
                cut_f = (F[i - 1] + F[i]) // 2 + 1
                m = (dets["track_id"] == tid) & (dets["frame"] >= cut_f)
                dets.loc[m, "track_id"] = next_id
                colors.loc[(colors["track_id"] == tid) & (colors["frame"] >= cut_f), "track_id"] = next_id
                tid, next_id, cuts = next_id, next_id + 1, cuts + 1
                i += win
            else:
                i += 1
    dets.attrs["cuts"] = cuts
    return dets


def revote_split_teams(dets: pd.DataFrame, colors: pd.DataFrame, first_new: int, margin: float = 0.03) -> int:
    """Los trozos que salen de split_switches heredan el voto de equipo del tramo original, que se votó con los
    primeros recortes (el jugador de ANTES del cambio). Se les vuelve a dar equipo por el color de la camiseta: el
    del centro de color de cada equipo (tramos sin cortar) más parecido. Gemelo, 60 s: el 0-6 salía del rival porque
    heredó el voto del jugador con el que ByteTrack lo cambió, y un pase contaba como pérdida."""
    top = colors.assign(h=colors["hist"].map(lambda h: h[:len(h) // 2]))
    mean = top.groupby("track_id")["h"].apply(lambda v: np.mean(np.stack(v.to_numpy()), axis=0))
    team = dets.dropna(subset=["team_vote"]).groupby("track_id")["team_vote"].agg(lambda v: v.mode().iloc[0])
    old = [t for t in team.index if t < first_new and t in mean.index]
    cent = {}
    for k in (0, 1):
        m = [mean[t] for t in old if team[t] == k]
        if len(m) >= 2:
            cent[k] = np.mean(np.stack(m), axis=0)
    if len(cent) < 2:
        return 0
    changed = 0
    for t in [t for t in mean.index if t >= first_new and t in team.index]:
        s0, s1 = _sim(mean[t], cent[0]), _sim(mean[t], cent[1])
        new = 0 if s0 > s1 + margin else 1 if s1 > s0 + margin else team[t]
        if new != team[t]:
            dets.loc[dets["track_id"] == t, "team_vote"] = float(new); changed += 1
    return changed


def kit_groups(colors: pd.DataFrame, k: int = 4) -> dict[int, int]:
    """Agrupa los tramos por color de camiseta (dos equipos, árbitro, portero) con KMeans."""
    from sklearn.cluster import KMeans
    m = colors.groupby("track_id")["hist"].apply(lambda h: np.mean(np.stack(h.to_numpy()), axis=0))
    X = np.sqrt(np.stack(m.to_numpy())[:, :128])   # solo la parte de arriba; raíz = distancia de Hellinger
    lab = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(X)
    return dict(zip(m.index.astype(int), lab.astype(int)))


def tracklet_table(dets: pd.DataFrame) -> pd.DataFrame:
    g = dets.sort_values("frame").groupby("track_id")
    t = pd.DataFrame({
        "start": g["frame"].min(), "end": g["frame"].max(), "n": g.size(),
        "cls": g["cls"].agg(lambda c: c.mode().iloc[0]),
        "team": g["team_vote"].agg(lambda v: v.dropna().mode().iloc[0] if v.notna().any() else np.nan),
    })
    return t[t["n"] >= MIN_FRAMES]


def appearance(colors: pd.DataFrame, k: int = 4) -> dict[int, tuple]:
    """Color medio de los k primeros y k últimos muestreos de cada tramo."""
    out = {}
    for tid, c in colors.sort_values("frame").groupby("track_id"):
        H = np.stack(c["hist"].to_numpy())
        out[int(tid)] = (H[:k].mean(0), H[-k:].mean(0))
    return out


def _sim(h1, h2) -> float:
    if h1 is None or h2 is None:
        return 0.5
    return float(np.sum(np.sqrt(h1 * h2)) / 2.0)   # Bhattacharyya (0..1) promediado sobre las 2 partes


def stitch(dets: pd.DataFrame, M: np.ndarray, ok: np.ndarray, fps: float, app: dict, kit: dict[int, int],
           sig_fn=None) -> tuple[dict[int, int], dict]:
    """Devuelve (track_id original -> id unido, diagnóstico).

    sig_fn (opcional): función [(tid, "end"|"start")] -> {clave: huella SigLIP normalizada}. Si se da, la huella del
    final de A y la del principio de B entran en el coste (tests/eval_link.py: con huecos de 3 s el acierto pasa del
    74 % al 89 % en cámara fija) y la estatura aparente (alto del recuadro relativo al esperado en esa altura de la
    imagen) también."""
    n = len(M)
    seg = np.cumsum(~ok)
    C = np.zeros_like(M)
    for t in range(n):
        C[t] = np.eye(3) if (t == 0 or not ok[t]) else M[t] @ C[t - 1]
        C[t] /= C[t][2, 2]
    tracks = tracklet_table(dets)
    by = {tid: g.sort_values("frame") for tid, g in dets[dets["track_id"].isin(tracks.index)].groupby("track_id")}

    def end_state(tid, head):
        g = by[tid].head(3) if head else by[tid].tail(3)
        f = int(g["frame"].iloc[0] if head else g["frame"].iloc[-1])
        foot = np.array([((g["x1"] + g["x2"]) / 2).mean(), g["y2"].mean()])
        h = float((g["y2"] - g["y1"]).mean())
        return f, foot, h

    ends = {tid: end_state(tid, False) for tid in tracks.index}
    starts = {tid: end_state(tid, True) for tid in tracks.index}
    order = tracks.sort_values("start")
    start_frames = order["start"].to_numpy()
    ids = order.index.to_numpy()
    max_gap = int(MAX_GAP_S * fps)
    group = lambda c: "ref" if c == 3 else "play"   # noqa: E731  porteros y jugadores pueden mezclarse por error de clase

    cands = []
    for a, ra in tracks.iterrows():
        fa, pa, ha = ends[a]
        lo, hi = np.searchsorted(start_frames, fa + 1), np.searchsorted(start_frames, fa + max_gap + 1)
        for b in ids[lo:hi]:
            rb = tracks.loc[b]
            if a not in kit or b not in kit or kit[a] != kit[b]:
                continue   # mismo color de camiseta (equipo, árbitro o portero)
            fb, pb, hb = starts[b]
            if seg[fa] != seg[fb]:
                continue
            q = C[fb] @ np.linalg.inv(C[fa]) @ np.array([pa[0], pa[1], 1.0])
            q = q[:2] / q[2]
            gap_s = (fb - fa) / fps
            px_per_m = max(8.0, (ha + hb) / 2 / PLAYER_H)
            maxd = (V_MAX * gap_s + 1.0) * px_per_m
            d = float(np.linalg.norm(q - pb))
            if d > maxd:
                continue
            ap = _sim(app[a][1], app[b][0]) if a in app and b in app else 0.0
            if ap < AP_MIN:
                continue
            size = abs(np.log(max(hb, 1) / max(ha, 1)))   # cambio de tamaño (tras zoom compensado ya pequeño)
            cost = 0.9 * d / maxd + 1.2 * (1 - ap) + 0.25 * gap_s / MAX_GAP_S + 0.3 * min(size, 1.0)
            cands.append((cost, a, b, d, ap, gap_s))
    n_sig = 0
    if sig_fn is not None and cands:
        keys = sorted({(a, "end") for _, a, *_ in cands} | {(b, "start") for _, _, b, *_ in cands})
        emb = sig_fn(keys)
        # estatura aparente: alto del recuadro / alto esperado a esa altura del pie (recta de todo el partido)
        fit = np.polyfit(dets["y2"], dets["y2"] - dets["y1"], 1)
        rel = lambda tid, head: float(np.log(max(1.0, (starts if head else ends)[tid][2])  # noqa: E731
                                            / max(5.0, np.polyval(fit, (starts if head else ends)[tid][1][1]))))
        out = []
        for cost, a, b, d, ap, gap_s in cands:
            ea, eb = emb.get((a, "end")), emb.get((b, "start"))
            if ea is not None and eb is not None:
                sim = float(np.dot(ea, eb))
                # 0,944: punto medio entre mismo jugador (0,964) y compañero distinto (0,924), eval_reid
                cost += float(np.clip(SIG_W * (SIG_MID - sim), -0.45, 0.45))
                cost += 0.25 * min(abs(rel(a, False) - rel(b, True)) / 0.3, 1.0)
                n_sig += 1
            out.append((cost, a, b, d, ap, gap_s))
        cands = out
    cands.sort()
    succ, pred = {}, {}
    chain_of = {tid: tid for tid in tracks.index}           # representante de cada cadena
    members = {tid: [tid] for tid in tracks.index}
    # equipo y rol de cada cadena (por mayoría de fotogramas): toda la cadena debe ser coherente

    accepted = []
    for cost, a, b, d, ap, gap_s in cands:
        if cost > COST_MAX:
            break
        if a in succ or b in pred:
            continue
        ca, cb = chain_of[a], chain_of[b]
        if ca == cb:
            continue
        # no solapar en el tiempo con ningún tramo de la otra cadena
        span_a = [(tracks.loc[m, "start"], tracks.loc[m, "end"]) for m in members[ca]]
        span_b = [(tracks.loc[m, "start"], tracks.loc[m, "end"]) for m in members[cb]]
        if any(s1 <= e2 and s2 <= e1 for s1, e1 in span_a for s2, e2 in span_b):
            continue
        succ[a], pred[b] = b, a
        for m in members[cb]:
            chain_of[m] = ca
        members[ca] += members.pop(cb)
        accepted.append((a, b, round(cost, 2), round(d, 1), round(ap, 2), round(gap_s, 2)))
    mapping = {tid: int(chain_of[tid]) for tid in tracks.index}
    aps = [x[4] for x in accepted]
    diag = dict(tracklets=len(tracks), candidates=len(cands), links=len(accepted), chains=len(set(mapping.values())), with_signature=n_sig,
                appearance_p10_p50=[round(float(np.percentile(aps, q)), 2) for q in (10, 50)] if aps else None)
    return mapping, diag
