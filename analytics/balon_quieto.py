"""Lo que el detector llama balón y no se mueve: el balón de repuesto en la banda, el punto de penalti, una mancha del césped.

Se busca en la imagen y respecto al fondo, con el movimiento de cámara ya medido (camera_flow.npz), sin mirar los metros: con
el campo mal calibrado, el mismo balón de repuesto cambia de sitio 15 m. Un candidato que sigue pegado al fondo QUIETO_S
segundos o más no está en juego. Si es un balón parado de verdad (saque, falta), se guarda el último segundo, para no perder de
dónde sale el pase: se nota en que sale rodando, o en que deja de verse de golpe con su sitio a la vista.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

QUIETO_S = 2.0         # pegado al fondo este tiempo o más = quieto
VISTAS = 8             # y visto al menos estas veces
OLVIDO_S = 8.0         # se le sigue esperando este tiempo sin verlo (lo tapa un jugador, gana otro candidato)
CERCA = 0.004          # parte del lado largo de la imagen (8 px en 1920) que puede bailar; nunca menos de 3 px
ARRANQUE_S = 1.0       # lo que se guarda antes de echar a rodar
FIRME_S, FIRME = 2.0, 0.6   # se le veía en más de esta parte de los últimos segundos…
FALTA_S = 1.5          # …y falta este tiempo con su sitio a la vista
SALIDA_S = 0.4         # al arrancar se le ve de nuevo, ya lejos del sitio, en este tiempo (o en 4 fotogramas analizados)

# elegir por trayectoria (medido a ciegas en e2b6 y 14f4: ver la ficha A-12)
CONF_0, SALTO, HUECO = 0.2, 2.0, 0.05
CLARO = 0.7                                                # así de claro vale aunque se vea suelto
VEL_MAX, MEMORIA_S = 0.6, 1.0                              # lados de imagen por segundo; tiempo que se sigue sin verlo

def fondo(meta: dict) -> dict | None:
    """Movimiento del fondo entre fotogramas: el medido o, con cámara fija, ninguno."""
    tam = (float(meta["width"]), float(meta["height"])) if meta.get("width") and meta.get("height") else None
    if meta.get("fixed_camera"):
        cortes = [int(c) for c in meta.get("camera_cuts") or [] if c > 0]                # quieta, salvo donde cambia de plano
        fr = np.array(sorted({*range(0, int(meta.get("frames") or 1), int(meta.get("frame_stride") or 1)), 0, *cortes}))
        return dict(frames=fr, M=np.tile(np.eye(3), (len(fr), 1, 1)), ok=~np.isin(fr, cortes), size=tam)
    if meta.get("camera_flow"):
        from pathlib import Path

        from .stabilize import load
        return dict(load(Path(meta["camera_flow"])), size=tam)
    return None


def _mueve(M, x, y):
    p = M @ np.array([x, y, 1.0])
    return p[0] / p[2], p[1] / p[2]


def quietos(ball: pd.DataFrame, flow: dict | None, fps: float, lado: float) -> np.ndarray:
    """Un valor por fila de `ball` (puede haber varias por fotograma): True si está quieta y no es el arranque de un saque.
    `lado`: el lado largo de la imagen, en píxeles."""
    fuera = np.zeros(len(ball), bool)
    if flow is None or not len(ball) or not len(flow["frames"]):
        return fuera
    fr = ball["frame"].to_numpy(int)
    xy = ball[["x_px", "y_px"]].to_numpy(float)
    por = {}
    analizados = np.asarray(flow["frames"], int)
    ancho, alto = flow.get("size") or (lado, lado)
    for i in np.flatnonzero(np.isfinite(xy).all(axis=1)):
        por.setdefault(int(fr[i]), []).append(int(i))
    tol, olvido = max(3.0, CERCA * lado), OLVIDO_S * fps
    paso = float(np.median(np.diff(analizados))) if len(analizados) > 1 else 1.0
    salida = max(SALIDA_S * fps, 4 * paso)                 # con pocos fotogramas analizados por segundo, más tiempo
    vivos, hechos = [], []                                 # cada sitio: posición ahora, posición inicial llevada, filas
    pasos = {int(f): k for k, f in enumerate(flow["frames"])}
    for f in range(min(min(por, default=0), int(flow["frames"][0])), max(max(por, default=-1), int(flow["frames"][-1])) + 1):
        k = pasos.get(f)
        if k is not None and k > 0:
            if flow["ok"][k]:
                M = flow["M"][k]
                for s in vivos:
                    s["p"], s["p0"] = _mueve(M, *s["p"]), _mueve(M, *s["p0"])
            else:                                          # corte de plano: no se sabe adónde ha ido el fondo
                hechos += vivos; vivos = []
        if k is not None:
            for s in vivos:
                x, y = s["p"]
                if f > s["f"][-1] and 0 <= x < ancho and 0 <= y < alto:
                    s["sin"] += paso
        if f not in por:
            continue
        sigue = []
        for s in vivos:
            (sigue if f - s["f"][-1] <= olvido else hechos).append(s)
        vivos = sigue
        for i in por[f]:
            d = [np.hypot(xy[i, 0] - s["p"][0], xy[i, 1] - s["p"][1]) for s in vivos]
            j = int(np.argmin(d)) if d else -1
            # el fondo medido se desvía un poco: se corrige despacio, y un balón que rueda lento se delata con p0
            if j >= 0 and d[j] <= tol and np.hypot(xy[i, 0] - vivos[j]["p0"][0], xy[i, 1] - vivos[j]["p0"][1]) <= \
                    tol * (2 + (f - vivos[j]["f"][0]) / (10 * fps)):
                s = vivos[j]
                s["p"] = tuple(.8 * a + .2 * b for a, b in zip(s["p"], xy[i]))
                s["i"].append(i); s["f"].append(f); s["v"] = []; s["sin"] = 0
            else:
                vivos.append(dict(p=tuple(xy[i]), p0=tuple(xy[i]), i=[i], f=[f], v=[], sin=0))
        for s in vivos:                                    # lo más cercano a cada sitio, medido sobre el fondo
            if 0 < f - s["f"][-1] <= salida:
                s["v"].append((f - s["f"][-1], min(np.hypot(xy[i, 0] - s["p"][0], xy[i, 1] - s["p"][1]) for i in por[f])))
    for s in hechos + vivos:
        if len(s["i"]) < VISTAS or s["f"][-1] - s["f"][0] < QUIETO_S * fps:
            continue
        ids, fs = np.array(s["i"]), np.array(s["f"])
        fuera[ids] = True
        if _arranca(s["v"], fps, tol, lado) or _se_fue(s, analizados, fps):
            fuera[ids[fs >= fs[-1] - ARRANQUE_S * fps]] = False
    return fuera


def _se_fue(s, analizados, fps) -> bool:
    """¿Se lo han llevado? Se le veía casi siempre y deja de verse de golpe con su sitio a la vista. Un objeto fijo seguiría."""
    f = np.array(s["f"]); antes = analizados[(analizados > f[-1] - FIRME_S * fps) & (analizados <= f[-1])]
    return len(antes) >= 4 and np.isin(antes, f).mean() >= FIRME and s["sin"] >= FALTA_S * fps


def _arranca(v, fps, tol, lado) -> bool:
    """¿Sale rodando? `v`: (fotogramas desde la última vez en su sitio, distancia al sitio) de lo que se ve justo después. Al
    menos 3 veces, cada vez más lejos y a una velocidad posible."""
    return (len(v) >= 3 and v[-1][1] > 2 * tol and all(x <= tol + .6 * lado * k / fps for k, x in v)
            and all(b[1] >= a[1] - tol for a, b in zip(v, v[1:])))


def sobran(ball: pd.DataFrame, flow: dict | None, fps: float, lado: float, elegido: bool = False) -> np.ndarray:
    """Las filas que se quitan al calcular. Si `elige` ya decidió sobre las detecciones, solo se mira lo que añadió después la
    búsqueda con zoom (`src` roi o wasb): volver a juzgarlas mezcladas podría borrar un saque ya dado por bueno."""
    q = quietos(ball, flow, fps, lado)
    if elegido:
        q &= ball["src"].isin(["roi", "wasb"]).to_numpy() if "src" in ball else False
    return q


def acumulado(flow: dict) -> tuple[np.ndarray, np.ndarray]:
    """(movimiento del fondo sumado hasta cada fotograma, a qué plano pertenece). Tras un corte se empieza de cero."""
    ff = np.asarray(flow["frames"], int)
    A, Z, pl = np.empty((len(ff), 3, 3)), np.eye(3), np.zeros(len(ff), int)
    for k in range(len(ff)):
        if k:
            Z = flow["M"][k] @ Z if flow["ok"][k] else np.eye(3)
            pl[k] = pl[k - 1] + (not flow["ok"][k])
        A[k] = Z
    return A, pl


def entre(flow: dict | None, f0, p0, f1, p1, frames) -> np.ndarray:
    """Dónde estaría en cada uno de `frames` algo visto en `p0` y en `p1`: recta sobre el terreno, contando lo que gira la
    cámara. Sin movimiento medido, o con un corte en medio, recta en la imagen."""
    fs = np.asarray(frames, int)
    w = ((fs - f0) / (f1 - f0))[:, None]
    a, b = np.tile(np.asarray(p0, float), (len(fs), 1)), np.tile(np.asarray(p1, float), (len(fs), 1))
    if flow is not None and len(flow["frames"]):
        if "_acum" not in flow:
            flow["_acum"] = acumulado(flow)
        A, pl = flow["_acum"]
        ix = lambda f: np.clip(np.searchsorted(flow["frames"], f, side="right") - 1, 0, len(pl) - 1)
        if pl[ix(f0)] == pl[ix(f1)]:
            def lleva(p, f):
                q = A[ix(fs)] @ np.linalg.inv(A[ix(f)]) @ np.array([p[0], p[1], 1.0])
                return q[:, :2] / q[:, 2:]
            a, b = lleva(p0, f0), lleva(p1, f1)
    return (1 - w) * a + w * b


def a_buscar(fr, xy, flow: dict | None, hueco: float, paso: int, cortes=()) -> dict[int, tuple[float, float]]:
    """{fotograma: dónde mirar} para los fotogramas analizados (uno de cada `paso`) en los que falta el balón, si el hueco no pasa
    de `hueco` fotogramas ni cruza un corte. Los de en medio de dos ya vistos no hacen falta: se interpolan."""
    d = {}
    for i in range(len(fr) - 1):
        a, b = int(fr[i]), int(fr[i + 1])
        if 1 < b - a <= hueco and not any(a < c <= b for c in cortes):
            fs = range(a + paso, b, paso)
            if len(fs):
                d.update({f: (float(x), float(y)) for f, (x, y) in zip(fs, entre(flow, a, xy[i], b, xy[i + 1], fs))})
    return d


def trayecto(cand: pd.DataFrame, flow: dict | None, fps: float, lado: float, cortes=(), salto_f: float | None = None) -> np.ndarray:
    """Las filas que forman la mejor trayectoria: una por fotograma como mucho. Cada candidato suma su confianza por encima de
    CONF_0; seguir a otro cuesta si queda tan lejos sobre el fondo que casi roza VEL_MAX (más allá no se puede) y según lo que falte
    entre medias, y empezar de nuevo cuesta SALTO. Una bota suelta no compensa ese coste; un balón que se ve varias veces, sí. Donde la trayectoria no pasa vale el más claro, si llega a CLARO.
    `cortes` y `salto_f` (cada cuántos fotogramas se analiza) hacen falta cuando no hay movimiento medido."""
    cand = cand.reset_index(drop=True)
    vale = np.isfinite(cand[["x_px", "y_px", "conf"]].to_numpy(float)).all(axis=1)
    d = cand[vale]
    d = d.iloc[np.argsort(d["frame"].to_numpy(), kind="stable")]
    fr, xy, gana = d["frame"].to_numpy(int), d[["x_px", "y_px"]].to_numpy(float), d["conf"].to_numpy(float) - CONF_0
    n = len(d)
    if not n:
        return np.zeros(len(cand), bool)
    # movimiento acumulado del fondo en cada fotograma, y a qué plano pertenece
    acum, plano, paso = np.tile(np.eye(3), (n, 1, 1)), np.zeros(n, int), 1.0
    if flow is not None and len(flow["frames"]):
        ff = np.asarray(flow["frames"], int)
        paso = float(np.median(np.diff(ff))) if len(ff) > 1 else 1.0
        A, pl = acumulado(flow)
        k = np.clip(np.searchsorted(ff, fr, side="right") - 1, 0, len(ff) - 1)
        acum, plano = A[k], pl[k]
    elif n > 1:
        paso = float(salto_f or (np.median(np.diff(np.unique(fr))) if len(np.unique(fr)) > 1 else 1.0))
    plano = plano + np.searchsorted(np.sort(np.asarray(list(cortes), int)), fr, side="right")
    fondo_xy = np.einsum("nij,nj->ni", np.linalg.inv(acum), np.column_stack([xy, np.ones(n)]))
    suma, antes = np.empty(n), np.full(n, -1)
    mejor, mejores, ini = (0.0, -1), [], 0
    for i in range(n):
        while fr[i] - fr[ini] > MEMORIA_S * fps or plano[ini] != plano[i]:
            ini += 1
        j0 = int(np.searchsorted(fr, fr[i]))               # los de su mismo fotograma no son anteriores
        base = mejores[j0 - 1] if j0 else (0.0, -1)
        suma[i], antes[i] = base[0] - SALTO + gana[i], base[1]
        if j0 > ini:
            p = fondo_xy[ini:j0] @ acum[i].T
            dt = (fr[i] - fr[ini:j0]) / fps
            lejos = np.hypot(*(p[:, :2] / p[:, 2:] - xy[i]).T) / (max(3.0, CERCA * lado) + VEL_MAX * lado * dt)
            v = np.where(lejos <= 1, suma[ini:j0] - SALTO / 2 * lejos ** 3 - HUECO * (dt * fps / paso - 1), -np.inf)
            k = int(v.argmax())
            if v[k] + gana[i] > suma[i]:
                suma[i], antes[i] = v[k] + gana[i], ini + k
        if suma[i] > mejor[0]:
            mejor = (float(suma[i]), i)
        mejores.append(mejor)
    si, i = np.zeros(n, bool), mejor[1]
    while i >= 0:
        si[i] = True
        i = antes[i]
    fuera = np.zeros(len(cand), bool)
    fuera[cand.index.get_indexer(d.index[si])] = True
    f, conf = cand["frame"].to_numpy(), cand["conf"].to_numpy(float)
    ya = set(f[fuera].tolist())
    claros = np.flatnonzero(vale & (np.nan_to_num(conf) >= CLARO))
    for i in claros[np.argsort(-conf[claros], kind="stable")]:
        if f[i] not in ya:
            fuera[i] = True
            ya.add(f[i])
    return fuera


def elige(cand: pd.DataFrame, flow: dict | None, fps: float, lado: float, cortes=(), salto_f: float | None = None) -> tuple[pd.DataFrame, int]:
    """(como mucho un candidato por fotograma: los que se mueven y siguen una trayectoria, fotogramas donde solo había algo quieto)."""
    if not len(cand):
        return cand, 0
    cand = cand.reset_index(drop=True)
    mueve = cand[~quietos(cand, flow, fps, lado)].reset_index(drop=True)
    b = mueve[trayecto(mueve, flow, fps, lado, cortes, salto_f)].sort_values("frame", kind="stable").reset_index(drop=True)
    return b, int(cand["frame"].nunique() - mueve["frame"].nunique())
