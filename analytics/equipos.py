"""De qué equipo es cada jugador, mirado muchas veces a lo largo de su seguimiento y no una sola vez.

El reparto anterior votaba un equipo por seguimiento. Falla por dos sitios: agrupa mal cuando hay sol y sombra o equipaciones
claras, y un seguimiento que salta de un jugador a un rival (cruces) queda entero en un equipo. En 8 vídeos etiquetados a
mano (research/equipos), 89 de 379 seguimientos mezclaban a los dos equipos.

Aquí, sin que nadie etiquete nada:
  1. cada 0,4 s se mira la camiseta y el pantalón de cada persona (histograma de color sin el césped);
  2. se agrupan los colores en muchos grupos pequeños y se juntan los que se parecen o salen seguidos en la misma persona
     (la misma camiseta al sol y a la sombra). Los dos conjuntos mayores son los equipos; el resto, árbitros, porteros y público;
  3. se repite con distintos tamaños y se queda lo que coincide; con lo seguro se entrena un clasificador para lo dudoso;
  4. cada seguimiento se parte donde el equipo cambia de forma sostenida.
Si no salen dos equipos claros no se toca nada: se queda el reparto anterior.
"""
from __future__ import annotations

import cv2
import numpy as np
import pandas as pd

CADA_S = 0.4
GRUPOS, SEMILLAS = (12, 14, 16, 18, 20), (0, 1)
RESOLUCION, PARECIDO = 0.7, 0.35       # elegidos con 6 vídeos etiquetados y comprobados en otros 2 (research/equipos)
PASO_SOMBRA, DESIGUAL = 0.12, 1.8      # ver _misma_camiseta
MISMOS = 0.4                           # dos pasadas hablan del mismo equipo si comparten esta parte de sus recortes
MAX_AJUSTE = 12000                     # recortes con los que se agrupa; el resto solo se clasifica
TROZO = 200                            # recortes seguidos de una persona que entran juntos al ajuste (80 s)
MIN_RECORTES = 150
MIN_REPARTO, MIN_ACUERDO = 0.15, 0.7   # cada equipo, al menos esta parte de los recortes; y coincidencia entre pasadas
CAMBIO = 0.004                         # probabilidad de que el seguimiento cambie de persona entre dos recortes
PARECIDAS = 0.06                       # con más saltos que estos, las dos equipaciones se confunden: se avisa
MIN_TRAMO_S = 1.2                      # un cambio más corto es un cruce o un recorte malo, no otra persona

_BL, _BA, _BB = np.linspace(0, 256, 5), np.r_[0, np.linspace(108, 168, 5), 256], np.r_[0, np.linspace(92, 180, 5), 256]


def rasgo(recorte: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(histograma de color de camiseta y pantalón, mediana Lab de la camiseta), sin el césped que se ve en los bordes."""
    r = cv2.resize(recorte, (32, 72), interpolation=cv2.INTER_AREA)
    lab, hsv = cv2.cvtColor(r, cv2.COLOR_BGR2LAB).astype(np.float32), cv2.cvtColor(r, cv2.COLOR_BGR2HSV)
    ref = np.median(np.concatenate([lab[:, :2].reshape(-1, 3), lab[:, -2:].reshape(-1, 3)]), 0)
    out, med = [], None
    for y0, y1, peso in ((11, 33, 1.0), (34, 47, 0.6)):
        z, h = lab[y0:y1, 7:25].reshape(-1, 3), hsv[y0:y1, 7:25].reshape(-1, 3)
        d = np.sqrt(((z[:, 1:] - ref[1:]) ** 2).sum(1) + (.35 * (z[:, 0] - ref[0])) ** 2)
        verde = (h[:, 0] >= 33) & (h[:, 0] <= 85) & (h[:, 1] > 70) & (h[:, 2] < 190) & (d < 25)
        k = (d > 9) & ~verde
        if k.sum() < 25:
            k = d >= np.sort(d)[-25]
        z = z[k]
        if med is None:
            med = np.median(z, 0)
        H = cv2.GaussianBlur(np.histogramdd(z, bins=[_BL, _BA, _BB])[0].astype(np.float32), (3, 3), .6)
        out.append(peso * np.sqrt(H.ravel() / max(H.sum(), 1)))
    return np.concatenate(out).astype(np.float32), med


def muestrea(video: str, dets: pd.DataFrame, fps: float, cada_s: float = CADA_S, avisa=None) -> dict:
    """Un recorte por persona cada `cada_s`. El vídeo se lee una vez, en orden."""
    paso = max(1, int(round(cada_s * fps)))
    d = dets[dets["track_id"].notna()].sort_values(["track_id", "frame"])
    d = d[~d.duplicated(["track_id", "frame"])]
    cubo = d["frame"] // paso
    d = d[~pd.DataFrame(dict(t=d["track_id"], c=cubo)).duplicated().to_numpy()]
    por = {f: g for f, g in d.groupby("frame")}
    cap, pos = cv2.VideoCapture(str(video)), -1
    F, T, X, M = [], [], [], []
    fs, dicho = sorted(por), -1
    for i, f in enumerate(fs):
        if avisa and 100 * i // len(fs) >= dicho + 5:
            dicho = 100 * i // len(fs); avisa(dicho)
        vivo = True
        while pos < f and vivo:
            vivo = cap.grab(); pos += 1
        if not vivo:
            break
        ok, img = cap.retrieve()
        if not ok:
            continue
        for r in por[f].itertuples():
            c = img[max(0, int(r.y1)):max(0, int(r.y2)), max(0, int(r.x1)):max(0, int(r.x2))]
            if c.shape[0] > 12 and c.shape[1] > 5:
                x, m = rasgo(c)
                F.append(int(f)); T.append(r.track_id); X.append(x); M.append(m)
    cap.release()
    o = np.lexsort((F, T)) if F else np.zeros(0, int)
    return dict(frame=np.array(F)[o], track=np.array(T)[o], X=np.array(X)[o], lab=np.array(M)[o])


def _conjuntos(A: np.ndarray, res: float) -> list[list[int]]:
    """Junta grupos mientras gane la modularidad (enlaces por encima de lo esperable por tamaño)."""
    A = A / max(A.sum(), 1e-9); d = A.sum(1)
    com = [[i] for i in range(len(A))]
    while len(com) > 2:
        B = np.array([[A[np.ix_(a, b)].sum() - res * d[a].sum() * d[b].sum() for b in com] for a in com])
        np.fill_diagonal(B, -9)
        i, j = sorted(np.unravel_index(B.argmax(), B.shape))
        if B[i, j] <= 0:
            break
        com[i] += com.pop(j)
    return com


def _misma_camiseta(N: np.ndarray, com: list[list[int]], n: np.ndarray) -> list[list[int]]:
    """Junta el sol y la sombra de una misma equipación. Un jugador pasa de uno a otro a menudo (13–19 % de sus cambios de
    recorte en 8 vídeos); entre dos equipos distintos solo se salta por un cruce (0,4–4,5 %). Si al juntar un equipo queda
    mucho mayor que el otro, no era eso (blanco y amarillo muy parecidos): se deja como estaba."""
    masa = [max(N[c].sum(), 1.0) for c in com]
    de = list(range(len(com)))
    for i in range(len(com)):
        for j in range(i):
            if N[np.ix_(com[i], com[j])].sum() / min(masa[i], masa[j]) > PASO_SOMBRA:
                de = [de[j] if x == de[i] else x for x in de]
    jun = [sum((c for c, x in zip(com, de) if x == k), []) for k in dict.fromkeys(de)]
    t = sorted((n[c].sum() for c in jun), reverse=True)
    return jun if len(t) > 1 and t[0] <= DESIGUAL * t[1] else com


def _pasada(X, track, k, semilla) -> tuple[np.ndarray, float]:
    """0/1 = equipos, 2 = otros. Y la parte de recortes del equipo menor."""
    from sklearn.cluster import KMeans
    km = KMeans(k, n_init=4, random_state=semilla).fit(X)
    g, C = km.labels_, km.cluster_centers_
    sig = track[1:] == track[:-1]
    N = np.zeros((k, k))
    np.add.at(N, (g[1:][sig], g[:-1][sig]), 1.0)
    N = N + N.T
    n = np.bincount(g, minlength=k).astype(float)
    S = np.exp(-(np.linalg.norm(C[:, None] - C[None], axis=2) / PARECIDO) ** 2) * np.outer(n, n)
    com = _conjuntos(N + S / S.sum() * max(N.sum(), 1.0), RESOLUCION)
    com = _misma_camiseta(N, com, n)
    com.sort(key=lambda c: -n[c].sum())
    de = np.full(k, 2)
    de[com[0]] = 0
    if len(com) > 1:
        de[com[1]] = 1
    return de[g], float(n[com[1]].sum() / n.sum()) if len(com) > 1 else 0.0


def descubre(X: np.ndarray, track: np.ndarray) -> tuple[np.ndarray | None, dict]:
    """Probabilidad de cada recorte de ser del equipo 0, del 1 o de ninguno. None si no salen dos equipos claros."""
    inf = dict(recortes=len(X))
    if len(X) < MIN_RECORTES:
        return None, dict(inf, motivo="pocos recortes")
    from sklearn.linear_model import LogisticRegression
    sel, ts = np.ones(len(X), bool), track
    if len(X) > MAX_AJUSTE:                                  # trozos seguidos, no recortes sueltos: la continuidad es parte del método
        orden = pd.Series(track).groupby(track).cumcount().to_numpy() // TROZO
        ts = pd.factorize(pd.MultiIndex.from_arrays([track, orden]))[0]
        ids = np.random.default_rng(0).permutation(ts.max() + 1)
        sel = np.isin(ts, ids[np.cumsum(np.bincount(ts)[ids]) <= MAX_AJUSTE])
    Xs, ts = X[sel], ts[sel]
    pas = [_pasada(Xs, ts, k, s) for k in GRUPOS for s in SEMILLAS]
    P = [p for p, m in pas if m >= MIN_REPARTO]
    inf["pasadas"] = f"{len(P)} de {len(pas)}"
    if len(P) < len(pas) / 2:
        return None, dict(inf, motivo="no salen dos equipos claros")

    def coincide(a, b):
        q = (a < 2) & (b < 2)
        return float((a[q] == b[q]).sum()), float((a[q] != b[q]).sum())
    base = P[int(np.argmax([sum(max(coincide(a, b)) for b in P) for a in P]))]
    V, usadas = np.zeros((len(Xs), 3)), 0
    for a in P:                                              # cada pasada llama 0 y 1 a lo que quiere: se alinean
        s, d = coincide(base, a)
        a = np.where((a < 2) & (d > s), 1 - a, a)
        # una pasada que toma el banquillo o el público por un equipo no vota: no habla de los mismos dos
        if min(((a == c) & (base == c)).sum() / max(1, ((a == c) | (base == c)).sum()) for c in (0, 1)) < MISMOS:
            continue
        V[np.arange(len(a)), a] += max(s, d); usadas += 1
    inf["pasadas"] = f"{usadas} de {len(pas)}"
    if usadas < len(pas) / 2:
        return None, dict(inf, motivo="las pasadas no coinciden")
    V /= V.sum(1, keepdims=True)
    inf["acuerdo"] = round(float(V.max(1).mean()), 3)
    y, seguro = V.argmax(1), V.max(1) > .75
    if inf["acuerdo"] < MIN_ACUERDO or min((y[seguro] == 0).mean(), (y[seguro] == 1).mean()) < MIN_REPARTO:
        return None, dict(inf, motivo="las pasadas no coinciden")
    lr = LogisticRegression(C=3, max_iter=500).fit(Xs[seguro], y[seguro])
    p = np.full((len(X), 3), 1e-3)
    p[:, lr.classes_] = lr.predict_proba(X)
    p[sel] = .5 * p[sel] + .5 * V
    return p / p.sum(1, keepdims=True), inf


def lleva_dorsales(num: dict, antes: pd.DataFrame, ahora: pd.DataFrame) -> dict:
    """numbers.json («seguimiento:desde-hasta») con los números de seguimiento de después de cortar: cada lectura va con el
    trozo al que pertenece, y así un dorsal no pasa al rival con el que se cruzó."""
    ids = pd.Series(ahora["track_id"].to_numpy(), index=pd.MultiIndex.from_arrays([antes["track_id"], antes["frame"]])).sort_index()
    eq = ahora.groupby("track_id")["team_vote"].first().map({0.0: "A", 1.0: "B"})
    out = {}
    for k, v in num.items():
        t, f0, f1 = v.get("tid"), v.get("f0"), v.get("f1")
        if None in (t, f0, f1) or t not in ids.index.levels[0]:
            out[k] = v
            continue
        q = ids.loc[t]
        q = q[(q.index >= f0) & (q.index <= f1)]
        if not len(q):
            continue
        n = q.value_counts()
        if n.iloc[0] < .8 * n.sum():                          # la lectura mezcla a los dos: no se sabe de quién es
            continue
        t = int(n.index[0])
        e = eq.get(t)
        out[f"{t}:{f0}-{f1}"] = dict(v, tid=t, team=e if isinstance(e, str) else v.get("team"))
    return out


def _camino(L: np.ndarray) -> np.ndarray:
    """Equipo a lo largo de un seguimiento (Viterbi): cambia solo si varios recortes seguidos lo dicen."""
    A = np.full((3, 3), np.log(CAMBIO / 2)); np.fill_diagonal(A, np.log(1 - CAMBIO))
    s, atras = L[0].copy(), np.zeros((len(L), 3), int)
    for i in range(1, len(L)):
        z = s[:, None] + A
        atras[i], s = z.argmax(0), z.max(0) + L[i]
    o = [int(s.argmax())]
    for i in range(len(L) - 1, 0, -1):
        o.append(int(atras[i][o[-1]]))
    return np.array(o[::-1])


def _tramos(c: np.ndarray, frames: np.ndarray, fps: float) -> list[tuple[int, int, int]]:
    """[(primer recorte, último, equipo)], sin tramos más cortos que MIN_TRAMO_S (pasan al vecino mayor)."""
    b = np.r_[0, np.flatnonzero(np.diff(c)) + 1, len(c)]
    T = [[int(i), int(j) - 1, int(c[i])] for i, j in zip(b, b[1:])]
    while len(T) > 1:
        dur = [frames[t[1]] - frames[t[0]] for t in T]
        k = int(np.argmin(dur))
        if dur[k] >= MIN_TRAMO_S * fps:
            break
        v = max((x for x in (k - 1, k + 1) if 0 <= x < len(T)), key=lambda x: dur[x])
        T[v] = [min(T[v][0], T[k][0]), max(T[v][1], T[k][1]), T[v][2]]
        T.pop(k)
        i = 1
        while i < len(T):                                    # al quitar uno, sus dos vecinos pueden ser el mismo equipo
            if T[i][2] == T[i - 1][2]:
                T[i - 1][1] = T[i][1]; T.pop(i)
            else:
                i += 1
    return [tuple(t) for t in T]


def corrige(video: str, dets: pd.DataFrame, meta: dict, m: dict | None = None) -> pd.DataFrame:
    """Detecciones con el equipo de cada tramo y los seguimientos partidos donde cambian de persona. Anota en `meta` cómo ha
    ido (`team_split`) y, si se aplica, los colores de cada equipo. Si no salen dos equipos claros devuelve `dets` igual."""
    fps = float(meta.get("fps") or 25)
    m = m or muestrea(video, dets, fps, avisa=lambda p: print(f"equipos: {p}%", flush=True))
    p, inf = descubre(m["X"], m["track"])
    meta["team_split"] = inf
    if p is None:
        return dets
    from .pipeline import kit_hex
    c = p.argmax(1)
    seguros = [p[:, k] >= min(.8, np.quantile(p[c == k, k], .5)) if (c == k).any() else np.zeros(len(c), bool) for k in (0, 1)]
    if not all(x.any() for x in seguros):
        meta["team_split"] = dict(inf, motivo="no salen dos equipos claros")
        return dets
    med = [np.median(m["lab"][x], 0) for x in seguros]
    bgr = [cv2.cvtColor(np.uint8([[np.clip(x, 0, 255)]]), cv2.COLOR_LAB2BGR)[0, 0].astype(float) for x in med]
    # A y B, como los llamaba ya el análisis (al volver a analizar, el entrenador conserva los nombres); si no coincide con
    # ninguno, A = la equipación más clara
    viejo = pd.Series(m["track"]).map(dets.groupby("track_id")["team_vote"].first()).to_numpy(float) if "team_vote" in dets else np.full(len(c), np.nan)
    q = (c < 2) & np.isfinite(viejo)
    igual = float((viejo[q] == c[q]).mean()) if q.any() else 0.5
    if igual < 0.4 or (igual <= 0.6 and med[1][0] > med[0][0]):
        p, bgr = p[:, [1, 0, 2]], bgr[::-1]
    L = np.log(np.clip(p, .03, 1))
    d = dets.copy()
    votos, sig, cortes, de = {}, int(d["track_id"].max()) + 1, 0, np.zeros(len(c), int)
    ini = np.r_[0, np.flatnonzero(np.diff(m["track"])) + 1, len(m["track"])]
    filas = {t: i for t, i in d.groupby("track_id").indices.items()}
    fr, ids = d["frame"].to_numpy(), d["track_id"].to_numpy(copy=True)
    for a, b in zip(ini, ini[1:]):
        t, f = m["track"][a], m["frame"][a:b]
        T = _tramos(_camino(L[a:b]), f, fps)
        idx = filas[t]
        for n, (i, j, k) in enumerate(T):
            nuevo = t
            if n:
                nuevo, sig, cortes = sig, sig + 1, cortes + 1
                ids[idx[fr[idx] >= (f[i] + f[i - 1]) / 2]] = nuevo
            votos[nuevo] = np.nan if k == 2 else float(k)
            de[a + i:a + j + 1] = nuevo
    d["track_id"] = ids
    # sin recortes que mirar (muy lejos): vale el voto de antes solo si se sabe cuál de aquellos equipos es cada uno de estos
    resto = d["team_vote"] if "team_vote" in d and not 0.4 <= igual <= 0.6 else np.nan
    d["team_vote"] = d["track_id"].map(votos).where(d["track_id"].isin(votos), resto)
    lab = meta.get("track_lab")
    if lab:                                                  # color por seguimiento (árbitros): los trozos heredan el suyo
        from .teamcolor import descriptor
        for t, i in pd.Series(de).groupby(de).indices.items():
            v = descriptor(list(m["lab"][i]))
            if v is not None:
                lab[str(int(t))] = [round(float(x), 2) for x in v]
    meta["kit_colors"] = dict(zip("AB", (kit_hex(x) for x in bgr)))
    v = pd.Series(votos)
    # cuántas veces cambia el color de equipo entre dos recortes seguidos de la misma persona: 1–4 % en 8 vídeos y 8 % en el de
    # equipaciones casi iguales (blanco contra amarillo claro), que es también el que más falla
    s = (m["track"][1:] == m["track"][:-1]) & (c[1:] < 2) & (c[:-1] < 2)
    saltos = round(float((c[1:] != c[:-1])[s].mean()), 4) if s.any() else 0.0
    meta["team_split"] = dict(inf, cortes=cortes, saltos=saltos, parecidas=saltos > PARECIDAS, seguimientos=len(v), sin_equipo=int(v.isna().sum()))
    return d
