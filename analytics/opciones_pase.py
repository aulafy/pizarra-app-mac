"""Opciones de pase: en el momento de soltar el balón, qué compañeros había, con qué probabilidad llegaba el pase a
cada uno y cuánto valía. Como un motor de ajedrez: «elegiste esta; había esta otra».

Matemática sin entrenar, para que se pueda explicar y comprobar:
- **Probabilidad de que llegue** (intercepción): el balón va en línea recta a VEL_BALON m/s (VEL_BALON_LARGO si el
  pase es largo y va por alto: solo se puede cortar al final). Cada rival tarda REACCION s en reaccionar y corre a
  VEL_JUGADOR m/s hacia el punto de la línea que mejor le venga; si ya está a menos de ALCANCE, corta sin moverse. Si llega antes que el balón, lo corta. El margen de
  tiempo (rival − balón) pasa por una logística de anchura SIGMA: P(corta) = 1 / (1 + e^(margen/SIGMA)), y
  P(llega) = Π (1 − P(corta)) sobre los rivales a la vista. Es la idea del control del campo de Spearman (2018).
- **Valor de una zona**: una aproximación a la probabilidad de marcar desde ahí si el equipo sigue con el balón
  (más cerca de la portería y más centrado, más valor). No es un modelo entrenado: sirve para ordenar opciones.
- **Valor esperado de una opción** = P(llega) · valor(destino) − (1 − P(llega)) · valor para el rival del punto
  donde lo pierde (el punto medio de la línea, visto desde el otro lado).

Todo se calcula con los jugadores A LA VISTA en ese momento: la cámara no los ve a todos, así que cada pase dice
cuántos compañeros y rivales había en imagen. Con pocos rivales a la vista la probabilidad sale optimista.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

VEL_BALON = 15.0          # m/s, pase raso
VEL_BALON_LARGO = 20.0    # m/s, pase largo por alto
LARGO_M = 30.0            # a partir de aquí se supone por alto
TRAMO_ALTO = 0.2          # en un pase por alto solo se puede cortar el último 20 %
VEL_JUGADOR = 7.0         # m/s
REACCION = 0.6            # s
SIGMA = 0.25              # s, anchura de la logística
ALCANCE = 1.0             # m: un rival a menos de esto del balón lo toca sin moverse (cuerpo, pierna)
VENTANA = 3               # fotogramas alrededor del de salida en los que buscar a cada jugador
MIN_OPCION_M = 3.0        # compañeros a menos de esto del pasador no son una opción de pase
# Calibración (Platt): P = 1 / (1 + e^-(CAL_A · logit(P física) + CAL_B)). Ajustada el 21-12-2026 con 391 pases y
# pérdidas de 7 partidos amateur (tools/medir_opciones_pase.py); probada dejando fuera cada partido: AUC 0,812,
# Brier 0,171 frente a 0,235 de decir siempre la media. SIGMA, REACCION y ALCANCE se eligieron igual (9 combinaciones).
# La calibración es plana (CAL_A ≈ 0,3): con las posiciones medidas en vídeo amateur, un rival «encima de la línea»
# no siempre lo está de verdad. El motor ordena bien las opciones; sus porcentajes extremos son prudentes.
CAL_A, CAL_B = 0.350, 1.836
MARGEN_VALOR = 0.01       # por debajo de esta diferencia de valor esperado, dos opciones cuentan como igual de buenas
                          # (lejos del área los valores son de milésimas: ordenarlos sería ruido)
MISMO_M = 1.2             # dos puntos del mismo equipo más cerca que esto son la misma persona (doble etiqueta)


def valor_zona(x: float, y: float, L: float, W: float) -> float:
    """Valor aproximado de tener el balón en (x, y) atacando hacia x = L: cae con la distancia a la portería y con
    el ángulo. Entre 0 y ~0,3 (junto al punto de penalti, ~0,2)."""
    gx, gy = L, W / 2
    d = math.hypot(gx - x, gy - y)
    ang = math.atan2(7.32 * max(L - x, 0.1), (L - x) ** 2 + (y - gy) ** 2 - (7.32 / 2) ** 2)
    ang = ang if ang >= 0 else ang + math.pi
    return 0.3 * math.exp(-d / 14.0) * (0.35 + 0.65 * min(1.0, ang / 0.9))


def p_llega(origen, destino, rivales: np.ndarray, companeros: np.ndarray | None = None,
            peso: np.ndarray | None = None) -> float:
    """Probabilidad de que un pase de `origen` a `destino` no lo corte ningún rival (posiciones en metros).
    Un rival corta en un punto de la línea si llega antes que el balón Y antes que el compañero mejor colocado
    para ese punto (si el receptor está encima, el rival que llega tarde a él no gana el balón)."""
    o, d = np.asarray(origen, float), np.asarray(destino, float)
    dist = float(np.hypot(*(d - o)))
    if dist < 1e-6 or not len(rivales):
        return calibrar(1.0)
    largo = dist >= LARGO_M
    v = VEL_BALON_LARGO if largo else VEL_BALON
    s = np.linspace(dist * (1 - TRAMO_ALTO) if largo else 0.0, dist, 25)
    pts = o + np.outer(s / dist, d - o)                                   # puntos de la línea

    def t_llegar(gente):
        d = np.hypot(pts[None, :, 0] - gente[:, None, 0], pts[None, :, 1] - gente[:, None, 1])
        return np.where(d <= ALCANCE, 0.0, REACCION + (d - ALCANCE) / VEL_JUGADOR)

    t_b = s / v                                                           # cuándo pasa el balón por cada punto
    t_r = t_llegar(rivales)
    if companeros is not None and len(companeros):
        # duelo en cada punto: quien llega después del balón compite por el tiempo; si los dos llegan antes y
        # esperan, gana el que está más cerca (el que llega antes)
        t_c = t_llegar(np.asarray(companeros, float)).min(axis=0)[None, :]
        antes = (t_r <= t_b[None, :]) & (t_c <= t_b[None, :])
        dif = np.where(antes, t_r - t_c, np.maximum(t_r, t_b[None, :]) - np.maximum(t_c, t_b[None, :]))
    else:
        dif = t_r - t_b[None, :]
    margen = dif.min(axis=1)                                              # lo mejor que puede hacer cada rival
    p_corta = 1.0 / (1.0 + np.exp(np.clip(margen / SIGMA, -50, 50)))
    if peso is not None:                                                  # fantasmas: cuentan menos
        p_corta = p_corta * np.asarray(peso, float)
    return calibrar(float(np.prod(1.0 - p_corta)))


def calibrar(p_fisica: float) -> float:
    p = min(max(p_fisica, 1e-4), 1 - 1e-4)
    return 1.0 / (1.0 + math.exp(-(CAL_A * math.log(p / (1 - p)) + CAL_B)))


def opciones(origen, pasador: str, comp: dict, rivales: np.ndarray, L: float, W: float,
             peso: np.ndarray | None = None) -> list[dict]:
    """Una opción por compañero a la vista (posiciones atacando hacia x = L), ordenadas por valor esperado."""
    out = []
    o = np.asarray(origen, float)
    resto = np.array([v for k, v in comp.items() if k != pasador], float).reshape(-1, 2)
    for lab, (x, y) in comp.items():
        if lab == pasador or math.hypot(x - o[0], y - o[1]) < MIN_OPCION_M:
            continue
        p = p_llega(o, (x, y), rivales, resto, peso)
        mx, my = (o[0] + x) / 2, (o[1] + y) / 2
        ve = p * valor_zona(x, y, L, W) - (1 - p) * valor_zona(L - mx, W - my, L, W)
        out.append(dict(a=lab, x=round(float(x), 1), y=round(float(y), 1), p=round(p, 3), valor=round(ve, 4)))
    return sorted(out, key=lambda r: -r["valor"])


# Fantasmas: jugadores vistos hace poco que no están en cámara al soltar el balón. Su posición estimada es la
# última conocida, desplazada lo mismo que se ha movido el centro de su equipo desde entonces; su peso cae con el
# tiempo sin verlos (e^-t/FANT_TAU). Se descartan si caen encima de uno visible (será él con otra etiqueta).
# APAGADO: medido el 21-12-2026 (391 pases, 7 partidos, dejando fuera cada partido) no mejora: AUC 0,812 sin
# fantasmas; 0,810 con TAU 1,5-6 s; 0,813 con TAU 10 s y 30 s atrás (ruido); 0,806 con TAU 30 s. Con tan pocos
# rivales fuera de cámara bien estimados (1-3 por pase), su posición adivinada no aporta. Se deja para medir de nuevo
# con más partidos o con vídeo de cámara alta.
FANTASMAS = False
FANT_S = 8.0              # s hacia atrás en los que se buscan
FANT_TAU = 3.0            # s: a los 3 s sin verlo pesa un 37 %
FANT_MISMO_M = 4.0
FANT_MAX = 11             # jugadores por equipo como mucho (visibles + fantasmas)


def _fantasmas(tr: pd.DataFrame, f: int, fps: float, foto: pd.DataFrame, centros: dict) -> pd.DataFrame:
    """Fantasmas en el fotograma f: label, team_label, x, y, peso (sin los equipos que no tengan centro ahora)."""
    w = tr[(tr["frame"] >= f - FANT_S * fps) & (tr["frame"] < f - VENTANA)]
    w = w[~w["label"].isin(set(foto["label"]))]
    if not len(w):
        return w.assign(peso=[])
    ult = w.sort_values("frame").drop_duplicates("label", keep="last")
    filas = []
    for k, g in ult.groupby("team_label"):
        vis = foto[foto["team_label"] == k]
        cen = centros.get(k)
        if not len(vis) or cen is None:
            continue
        ahora = vis[["x", "y"]].mean().to_numpy()
        hueco = FANT_MAX - len(vis)
        cand = []
        for r in g.itertuples():
            antes = cen.get(r.frame)
            dx, dy = (ahora - antes) if antes is not None else (0.0, 0.0)
            cand.append((math.exp(-(f - r.frame) / fps / FANT_TAU), r.label, k, r.x + dx, r.y + dy))
        quedan = []
        for c in sorted(cand, reverse=True):
            if len(quedan) >= hueco:
                break
            if all(math.hypot(c[3] - q.x, c[4] - q.y) >= FANT_MISMO_M for q in vis.itertuples()) and \
               all(math.hypot(c[3] - q[3], c[4] - q[4]) >= FANT_MISMO_M for q in quedan):
                quedan.append(c)
        filas += [dict(label=lb, team_label=k, x=x, y=y, peso=p) for p, lb, k, x, y in quedan]
    return pd.DataFrame(filas, columns=["label", "team_label", "x", "y", "peso"])


def _foto(tr: pd.DataFrame, f: int, primero: str | None = None) -> pd.DataFrame:
    """Posición de cada jugador a la vista en el fotograma más cercano a f (±VENTANA). El seguidor a veces deja a
    una persona con dos etiquetas (o la cambia dentro de la ventana): dos puntos del mismo equipo a menos de MISMO_M
    cuentan como uno; se queda el del fotograma más cercano (y siempre `primero`, el pasador)."""
    w = tr[(tr["frame"] >= f - VENTANA) & (tr["frame"] <= f + VENTANA)]
    if not len(w):
        return w
    w = w.assign(_d=(w["frame"] - f).abs(), _p=(w["label"] != primero)).sort_values(["_p", "_d"])
    w = w.drop_duplicates("label")
    quedan = []
    for r in w.itertuples():
        if all(q.team_label != r.team_label or math.hypot(q.x - r.x, q.y - r.y) >= MISMO_M for q in quedan):
            quedan.append(r)
    return w.loc[[q.Index for q in quedan]]


def analizar(events: pd.DataFrame, tracks: pd.DataFrame, ball: pd.DataFrame, fps: float, pitch) -> list[dict]:
    """Pases completados y pérdidas con su salida (release_s): las opciones que había, la elegida y la mejor."""
    from .roles import direction_by_frame
    if not len(events) or "release_s" not in events or not len(tracks) or not fps or fps <= 0:
        return []
    ev = events[events["type"].isin(["pass", "turnover"]) & events["release_s"].notna() & events["frame"].notna()]
    tr = tracks[~tracks["estimated"].astype(bool)] if "estimated" in tracks else tracks
    tr = tr[tr["role"].isin(["player", "goalkeeper"]) & tr["team_label"].isin(["A", "B"]) & tr["x"].notna() & tr["y"].notna()]
    if not len(tr):
        return []
    b = ball.dropna(subset=["frame"]).drop_duplicates("frame").set_index("frame")[["x", "y"]]   # una fila por fotograma
    L, W = pitch.length, pitch.width
    dfn = {t: direction_by_frame(tracks, t, pitch, fps) for t in ("A", "B")}
    centros = {k: {fr: np.array(v) for fr, v in g.groupby("frame")[["x", "y"]].mean().iterrows()}
               for k, g in tr.groupby("team_label")} if FANTASMAS else {}
    filas = []
    for e in ev.itertuples():
        f0, f1 = int(round(e.release_s * fps)), int(e.frame)
        if e.team not in dfn or f0 >= f1:
            continue
        foto = _foto(tr, f0, e.from_label)
        pas_f = foto[foto["label"] == e.from_label]
        if not len(pas_f) or pas_f.iloc[0].team_label != e.team:      # el pasador, visible y del equipo del evento
            continue
        dirn = dfn[e.team](f0)
        flip = (lambda x, y: (L - x, W - y)) if dirn < 0 else (lambda x, y: (x, y))
        pas = pas_f.iloc[0]
        ob = b.loc[f0].to_numpy(float) if f0 in b.index else np.array([np.nan, np.nan])
        o = flip(*(ob if np.isfinite(ob).all() and math.hypot(ob[0] - pas.x, ob[1] - pas.y) < 3 else (pas.x, pas.y)))
        comp = {r.label: flip(r.x, r.y) for r in foto.itertuples() if r.team_label == e.team}
        riv = np.array([flip(r.x, r.y) for r in foto.itertuples() if r.team_label != e.team], float).reshape(-1, 2)
        n_vis = len(riv)
        fan = _fantasmas(tr, f0, fps, foto, centros) if FANTASMAS else None
        fan = fan[fan["team_label"] != e.team] if fan is not None and len(fan) else None
        peso = None
        if fan is not None and len(fan):
            fx = np.array([flip(np.clip(x, 0, L), np.clip(y, 0, W)) for x, y in zip(fan["x"], fan["y"])], float)
            riv = np.vstack([riv, fx])
            peso = np.r_[np.ones(n_vis), fan["peso"].to_numpy(float)]
        ops = opciones(o, e.from_label, comp, riv, L, W, peso)
        # lo elegido: el pase va hacia donde estaba el balón al recibirlo (en una pérdida no se sabe a quién iba)
        d1 = b.loc[f1].to_numpy(float) if f1 in b.index else np.array([np.nan, np.nan])
        if not np.isfinite(d1).all():
            continue
        d1 = flip(*d1)
        resto = np.array([v for k, v in comp.items() if k != e.from_label], float).reshape(-1, 2)
        p_el = p_llega(o, d1, riv, resto, peso)
        a_quien = e.to_label if e.type == "pass" else None
        el = next((r for r in ops if r["a"] == a_quien), None)
        # «mejor» solo si supera a la elegida por un margen claro; si no, la elegida ya era tan buena como la mejor
        mejor = ops[0] if ops and (el is None or ops[0]["valor"] - el["valor"] >= MARGEN_VALOR) else el
        vistas = ops[:6]
        if el is not None and el not in vistas:
            vistas = vistas[:5] + [el]                                    # la elegida siempre se dibuja
        filas.append(dict(
            frame=f1, f0=f0, t=round(f0 / fps, 2), tipo=e.type, equipo=e.team, de=e.from_label, a=a_quien,
            ox=round(o[0], 1), oy=round(o[1], 1), dx=round(d1[0], 1), dy=round(d1[1], 1),
            p_elegida=round(p_el, 3), valor_elegida=el["valor"] if el else None,
            mejor=mejor, opciones=vistas,
            vistos=dict(companeros=len(comp) - 1, rivales=n_vis), ataca=int(dirn),
            rivales=[[round(float(x), 1), round(float(y), 1)] for x, y in riv[:n_vis]],
            fantasmas=[[round(float(x), 1), round(float(y), 1), round(float(p), 2)]
                       for (x, y), p in zip(riv[n_vis:], (peso[n_vis:] if peso is not None else []))]))
    return filas


def resumen(filas: list[dict]) -> dict:
    """Por jugador: pases con opciones, cuántas veces eligió la de más valor y cuánto valor dejó sin usar."""
    por = {}
    for r in filas:
        if r["tipo"] != "pass" or r["valor_elegida"] is None or not r["mejor"]:
            continue
        s = por.setdefault(r["de"], dict(pases=0, mejor=0, perdido=0.0))
        s["pases"] += 1
        s["mejor"] += r["mejor"]["a"] == r["a"]
        s["perdido"] += max(0.0, r["mejor"]["valor"] - r["valor_elegida"])
    return {k: dict(v, perdido=round(v["perdido"], 3)) for k, v in por.items()}
