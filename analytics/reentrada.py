"""Reentradas: unir al jugador que sale del plano con el tramo con que vuelve.

El unidor general (stitch.py) acepta la unión más barata de una en una y solo mira 6 s. Cuando la cámara de
aficionado deja a un jugador fuera, el hueco suele ser más largo y hay varios compañeros fuera a la vez: elegir
mal junta a dos personas, que es peor que dejarlas separadas.

Aquí, en coordenadas sin movimiento de cámara (metros si se pasa px_por_m=1):
  - la posición de vuelta se predice con la velocidad del último medio segundo (solo el primer segundo: después el
    jugador puede haber cambiado de rumbo) y la duda crece con el hueco;
  - solo compiten los tramos que terminan antes de que empiece el otro, del mismo color y sin solaparse;
  - una unión se acepta solo si es la mejor para los dos extremos y gana con margen a la segunda opción
    (si dos compañeros fuera encajan igual, no se une ninguno).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MAX_HUECO_S = 45.0
SIGMA0_M, SIGMA_V = 3.0, 4.0     # duda inicial (m) y crecimiento (m por segundo^0,7)
COSTE_MAX = 3.0                  # en desviaciones
MARGEN = 0.1                     # la segunda opción debe costar al menos esto más


def extremos(dets: pd.DataFrame, fps: float, pos, centro: np.ndarray | None = None) -> pd.DataFrame:
    """Por tramo: inicio, fin, posición y velocidad en cada extremo (metros) y metros por píxel.
    pos(frame, x, y) -> (X, Y) en un plano común sin movimiento de cámara."""
    filas = []
    k = max(2, int(0.5 * fps))
    for tid, g in dets.sort_values("frame").groupby("track_id"):
        if len(g) < 3:
            continue
        fx = ((g["x1"] + g["x2"]) / 2).to_numpy(); fy = g["y2"].to_numpy(); fr = g["frame"].to_numpy()
        P = np.array([pos(f, x, y) for f, x, y in zip(fr, fx, fy)])
        def vel(sl):
            idx = np.arange(len(fr))[sl]
            if len(idx) < 2 or fr[idx[-1]] == fr[idx[0]]:
                return np.zeros(2)
            return (P[idx[-1]] - P[idx[0]]) / ((fr[idx[-1]] - fr[idx[0]]) / fps)
        filas.append(dict(track_id=tid, f0=int(fr[0]), f1=int(fr[-1]), p0=P[0], p1=P[-1],
                          v0=vel(slice(0, k)), v1=vel(slice(-k, None)),
                          rel=(P - centro[fr]).mean(0) if centro is not None else np.zeros(2)))
    return pd.DataFrame(filas).set_index("track_id")


PUESTO = 0.0                     # peso del puesto (posición media respecto al bloque)
PUESTO_S = 8.0                   # m de diferencia de puesto que cuentan como una desviación
ARRASTRE = 0.5                   # cuánto sigue el jugador de fuera al bloque que se ve (0..1)


def bloque(dets: pd.DataFrame, pos, n: int) -> np.ndarray:
    """Centro de los jugadores a la vista por fotograma (plano común), suavizado 1 s y rellenado."""
    fx = ((dets["x1"] + dets["x2"]) / 2).to_numpy(); fy = dets["y2"].to_numpy(); fr = dets["frame"].to_numpy()
    P = np.array([pos(f, x, y) for f, x, y in zip(fr, fx, fy)])
    df = pd.DataFrame({"f": fr, "x": P[:, 0], "y": P[:, 1]}).groupby("f").mean().reindex(range(n))
    df = df.interpolate().bfill().ffill().rolling(25, center=True, min_periods=1).mean()
    return df.to_numpy()


def candidatos(T: pd.DataFrame, fps: float, grupo: dict | None = None, centro: np.ndarray | None = None) -> list[tuple]:
    out = []
    f0 = T["f0"].to_numpy(); ids = T.index.to_numpy()
    for a, ra in T.iterrows():
        for b in ids[(f0 > ra.f1) & (f0 <= ra.f1 + MAX_HUECO_S * fps)]:
            if grupo is not None and grupo.get(a) != grupo.get(b):
                continue
            rb = T.loc[b]
            gap = (rb.f0 - ra.f1) / fps
            t1 = min(gap, 1.0)
            arr = ARRASTRE * (centro[rb.f0] - centro[ra.f1]) if centro is not None else 0.0
            pred_a = ra.p1 + ra.v1 * t1 + arr            # hacia delante desde A, con el bloque
            pred_b = rb.p0 - rb.v0 * t1 - arr            # hacia atrás desde B
            d = 0.5 * (np.linalg.norm(rb.p0 - pred_a) + np.linalg.norm(ra.p1 - pred_b))
            # velocidad media imposible: descartar
            if np.linalg.norm(rb.p0 - ra.p1) > 9.0 * gap + 2.0:
                continue
            sigma = SIGMA0_M + SIGMA_V * gap ** 0.7
            extra = 0.0
            if PUESTO and centro is not None and "rel" in T.columns:
                extra = PUESTO * float(np.linalg.norm(ra.rel - rb.rel)) / PUESTO_S
            out.append((d / sigma + extra + 0.02 * gap, a, b))
    return out


def resolver(T: pd.DataFrame, cands: list[tuple]) -> dict[int, int]:
    """Uniones aceptadas por ronda: mejor para A y para B, con margen. Las cadenas no se solapan en el tiempo."""
    succ, pred = {}, {}
    cadena = {t: t for t in T.index}
    miembros = {t: [t] for t in T.index}
    vivos = [c for c in cands if c[0] <= COSTE_MAX + MARGEN]
    cambio = True
    while cambio:
        cambio = False
        vivos = [c for c in vivos if c[1] not in succ and c[2] not in pred and cadena[c[1]] != cadena[c[2]]]
        porA, porB = {}, {}
        for c in sorted(vivos):
            porA.setdefault(c[1], []).append(c); porB.setdefault(c[2], []).append(c)
        for c in sorted(vivos):
            coste, a, b = c
            if coste > COSTE_MAX or a in succ or b in pred:
                continue
            la, lb = porA[a], porB[b]
            if la[0] is not c or lb[0] is not c:
                continue
            seg = min([x[0] for x in la[1:2]] + [x[0] for x in lb[1:2]] + [np.inf])
            if seg - coste < MARGEN:
                continue
            ca, cb = cadena[a], cadena[b]
            if ca == cb:
                continue
            sa = [(T.loc[m, "f0"], T.loc[m, "f1"]) for m in miembros[ca]]
            sb = [(T.loc[m, "f0"], T.loc[m, "f1"]) for m in miembros[cb]]
            if any(s1 <= e2 and s2 <= e1 for s1, e1 in sa for s2, e2 in sb):
                continue
            succ[a], pred[b] = b, a
            for m in miembros[cb]:
                cadena[m] = ca
            miembros[ca] += miembros.pop(cb)
            cambio = True
            break                                       # recalcular segundas opciones con lo ya unido
    return {int(t): int(c) for t, c in cadena.items()}


def unir_banco(v: pd.DataFrame, fps: float = 25.0) -> dict[int, int]:
    """Para tools/eval_fuera_camara.py: plano fijo, metros por la altura del recuadro (1,8 m)."""
    h = float((v["y2"] - v["y1"]).median())
    m = 1.8 / h
    pos = lambda f, x, y: (x * m, y * m)  # noqa: E731
    C = bloque(v, pos, int(v["frame"].max()) + 1)
    T = extremos(v, fps, pos, C)
    return resolver(T, candidatos(T, fps, centro=C))


def huecos_largos(dets: pd.DataFrame, mapping: dict[int, int], fps: float, pos, min_hueco_s: float = 6.0,
                  kit: dict[int, int] | None = None) -> dict[int, int]:
    """Segunda pasada tras stitch.py: une cadenas ya formadas solo a través de huecos más largos que los suyos.
    kit (track_id -> grupo de color): solo se unen cadenas del mismo color (por mayoría de sus tramos)."""
    d = dets.copy()
    d["track_id"] = d["track_id"].map(lambda t: mapping.get(t, t))
    C = bloque(d, pos, int(d["frame"].max()) + 1)
    T = extremos(d, fps, pos, C)
    grupo = None
    if kit is not None:
        votos: dict[int, list] = {}
        for t, c in mapping.items():
            if t in kit:
                votos.setdefault(c, []).append(kit[t])
        grupo = {c: max(set(v), key=v.count) for c, v in votos.items()}
    cands = [c for c in candidatos(T, fps, grupo, centro=C) if (T.loc[c[2], "f0"] - T.loc[c[1], "f1"]) / fps > min_hueco_s]
    cad = resolver(T, cands)
    return {t: cad.get(c, c) for t, c in mapping.items()}
