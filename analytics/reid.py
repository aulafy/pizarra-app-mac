"""Re-identificación de jugadores con huecos largos (salen de plano y vuelven), en coordenadas del campo.

Segunda unión, después de stitch (que solo une huecos de hasta 6 s en la imagen). Une un tramo A que termina con un
tramo B que empieza hasta MAX_GAP_S después si:
  - son del mismo equipo y rol, y no coinciden en el tiempo con ningún tramo de la cadena del otro;
  - B empieza donde A pudo llegar corriendo (≤ V_MAX m/s de media durante el hueco, más un margen);
  - juegan en la misma zona del campo (posición media normalizada a la dirección de ataque de su equipo);
  - su huella visual (SigLIP) se parece (si la huella demuestra servir: ver tests/eval_reid.py).
Se aceptan de menor a mayor coste, de forma voraz.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .tactics import _directions

MAX_GAP_S = 120.0
V_MAX = 6.5          # m/s de media fuera de plano (un jugador no esprinta 2 minutos seguidos)
MARGIN_M = 4.0
ZONE_MAX_M = 22.0    # diferencia máxima de zona habitual
COST_MAX = 1.0


def chain_table(tracks: pd.DataFrame, fps: float, n: int, dirs: np.ndarray | None = None, L: float = 105.0,
                W: float = 68.0) -> pd.DataFrame:
    t = tracks[~tracks["estimated"].astype(bool) & tracks["role"].isin(["player", "goalkeeper"])
               & tracks["team_label"].isin(["A", "B"])]
    if dirs is None:
        dirs = _directions(t, n, fps)
    k = t["team_label"].map({"A": 0, "B": 1}).to_numpy()
    flip = dirs[t["frame"].to_numpy(), k] < 0
    t = t.assign(xn=np.where(flip, L - t["x"], t["x"]), yn=np.where(flip, W - t["y"], t["y"]))
    g = t.sort_values("frame").groupby("track_id")
    first, last = g.first(), g.last()
    tab = pd.DataFrame({
        "team": first["team_label"], "role": first["role"], "start": first["frame"], "end": last["frame"],
        "x0": first["x"], "y0": first["y"], "x1": last["x"], "y1": last["y"],
        "zx": g["xn"].median(), "zy": g["yn"].median(), "frames": g.size()})
    return tab


def link(tab: pd.DataFrame, fps: float, emb: dict | None = None, w_app: float = 1.0) -> tuple[dict, dict]:
    """Devuelve (track_id -> id de cadena, diagnóstico)."""
    order = tab.sort_values("start")
    starts = order["start"].to_numpy(); ids = order.index.to_numpy()
    maxg = int(MAX_GAP_S * fps)
    cands = []
    for a, ra in tab.iterrows():
        lo, hi = np.searchsorted(starts, ra["end"] + 1), np.searchsorted(starts, ra["end"] + maxg + 1)
        for b in ids[lo:hi]:
            rb = tab.loc[b]
            if rb["team"] != ra["team"] or rb["role"] != ra["role"]:
                continue
            gap = (rb["start"] - ra["end"]) / fps
            d = float(np.hypot(rb["x0"] - ra["x1"], rb["y0"] - ra["y1"]))
            maxd = V_MAX * gap + MARGIN_M
            if d > maxd:
                continue
            zone = float(np.hypot(rb["zx"] - ra["zx"], rb["zy"] - ra["zy"]))
            if zone > ZONE_MAX_M:
                continue
            app = 0.0
            if emb is not None and a in emb and b in emb:
                app = 1.0 - float(np.dot(emb[a], emb[b]))          # 0 = idénticas
            cost = 0.5 * d / maxd + 0.6 * zone / ZONE_MAX_M + 0.2 * gap / MAX_GAP_S + w_app * app
            cands.append((cost, a, b))
    cands.sort()
    chain = {t: t for t in tab.index}; members = {t: [t] for t in tab.index}
    span = {t: [(tab.loc[t, "start"], tab.loc[t, "end"])] for t in tab.index}
    succ, pred, n_links = set(), set(), 0
    for cost, a, b in cands:
        if cost > COST_MAX:
            break
        if a in succ or b in pred:
            continue
        ca, cb = chain[a], chain[b]
        if ca == cb or any(s1 <= e2 and s2 <= e1 for s1, e1 in span[ca] for s2, e2 in span[cb]):
            continue
        succ.add(a); pred.add(b); n_links += 1
        for m in members[cb]:
            chain[m] = ca
        members[ca] += members.pop(cb); span[ca] += span.pop(cb)
    return chain, dict(candidates=len(cands), links=n_links, chains=len(members))


OUTSIDE_M = 1.0       # margen fuera de las líneas
OUTSIDE_SHARE = 0.8   # tramos que pasan más de esto fuera del campo: banquillo, calentamiento, recogepelotas, la red
KIT_K = 8             # grupos de aspecto (huella SigLIP)
GK_KIT_SHARE = 0.35   # grupo con al menos esta proporción de tramos de portero = equipación de portero
GK_TEAM_SHARE = 0.8


def clean_identities(tracks: pd.DataFrame, emb: dict | None, L: float = 105.0, W: float = 68.0) -> tuple[set, dict, dict]:
    """Antes de unir: (tramos a quitar, tramos que pasan a portero {id: equipo}, diagnóstico).

    - Fuera del campo: jugadores/porteros cuyas posiciones medidas están casi siempre fuera de las líneas.
    - Equipación de portero: el detector a veces llama "jugador" al portero (y el clasificador de equipos, que solo
      conoce dos camisetas, le asigna cualquiera). Se agrupan las huellas por aspecto; un grupo donde abundan los
      porteros es una equipación de portero y todos sus tramos pasan a portero del equipo mayoritario del grupo.
      Los grupos de jugadores de campo no se tocan: la huella no distingue bien a los de un equipo de los del otro
      cuando hay varios en el recorte.
    """
    t = tracks[~tracks["estimated"].astype(bool) & tracks["role"].isin(["player", "goalkeeper"])]
    out = (t["x"] < -OUTSIDE_M) | (t["x"] > L + OUTSIDE_M) | (t["y"] < -OUTSIDE_M) | (t["y"] > W + OUTSIDE_M)
    share = out.groupby(t["track_id"]).mean()
    drop = set(share.index[share > OUTSIDE_SHARE].astype(int))
    to_gk, diag = {}, dict(dropped=len(drop), dropped_frames=int(t["track_id"].isin(drop).sum()))
    if emb:
        info = t[~t["track_id"].isin(drop)].groupby("track_id").agg(team=("team_label", "first"), role=("role", "first"))
        info = info[info.index.isin(list(emb)) & info["team"].isin(["A", "B"])]
        if len(info) >= 4 * KIT_K:
            from sklearn.cluster import KMeans
            E = np.stack([emb[int(i)] for i in info.index])
            info["c"] = KMeans(KIT_K, n_init=10, random_state=0).fit(E).labels_
            kits = []
            for c, g in info.groupby("c"):
                gk = g[g["role"] == "goalkeeper"]
                if len(gk) < GK_KIT_SHARE * len(g):
                    continue
                team = gk["team"].value_counts()
                if team.iloc[0] < GK_TEAM_SHARE * len(gk):
                    continue
                kits.append(dict(cluster=int(c), tracks=len(g), team=team.index[0]))
                for tid in g.index[g["role"] != "goalkeeper"]:
                    to_gk[int(tid)] = team.index[0]
            diag["gk_kits"] = kits
    diag["to_goalkeeper"] = len(to_gk)
    return drop, to_gk, diag


def concentration(tracks: pd.DataFrame, mapping: dict | None, fps: float) -> dict:
    """Calidad sin verdad de campo: qué parte del tiempo seguido de cada equipo explican sus 11 y 14 cadenas más largas
    (con identidades perfectas, ~100 % con 11-14 jugadores) y cuántas cadenas pasan de 5 minutos."""
    t = tracks[~tracks["estimated"].astype(bool) & tracks["role"].isin(["player", "goalkeeper"])
               & tracks["team_label"].isin(["A", "B"])]
    tid = t["track_id"].map(mapping).fillna(t["track_id"]) if mapping else t["track_id"]
    out = {}
    for k in "AB":
        dur = tid[t["team_label"] == k].value_counts().sort_values(ascending=False) / fps
        out[k] = dict(top11=round(float(dur.head(11).sum() / dur.sum()), 3), top14=round(float(dur.head(14).sum() / dur.sum()), 3),
                      over5min=int((dur > 300).sum()), chains=int(len(dur)), longest_min=round(float(dur.iloc[0] / 60), 1))
    return out
