"""Fases de gestos concretos a partir de la pose suavizada: golpeo de balón y aterrizaje tras un salto.

EXPERIMENTAL. Heurísticas en 2D para señalar momentos que mirar en el vídeo; no puntúan la técnica.

Golpeo: el pie que golpea alcanza un pico de velocidad muy superior al de la carrera (en alturas corporales por
segundo, para no depender del zoom) mientras el otro pie está apoyado. Se marcan:
  - armado: flexión máxima de rodilla de la pierna que golpea en los 0,4 s previos;
  - impacto: pico de velocidad del pie;
  y se miden la rodilla y la cadera de la pierna que golpea, la rodilla y el valgo de la pierna de apoyo y el tronco.

Aterrizaje: los dos pies en el aire ≥ 0,2 s con subida y bajada de la pelvis, y luego contacto. Se marcan el contacto
inicial (el primer pie) y la flexión máxima de rodilla en los 0,6 s siguientes; se miden la diferencia de tiempo entre
pies, la rodilla en el contacto y en la flexión máxima, el valgo (si se ve de frente) y el tronco. Se aplica a gestos libres
(no a una prueba de salto controlada).
"""
from __future__ import annotations

import numpy as np

from .metricas import DEDO, PELVIS, TALON, TOB


def _en_apoyo(apoyos: dict, T: int) -> dict[str, np.ndarray]:
    m = {l: np.zeros(T, bool) for l in "id"}
    for l in "id":
        for a, b in apoyos[l]:
            m[l][a:b] = True
    return m


def _v(serie, t):
    x = serie[t] if 0 <= t < len(serie) else np.nan
    return float(x) if not np.isnan(x) else float("nan")


def golpeos(P, ang, apoyos, vista, altura, fps, umbral_hs: float = 6.0) -> list[dict]:
    T = len(P)
    h = float(np.nanmedian(altura))
    apoyo = _en_apoyo(apoyos, T)
    if T < 5:
        return []
    vel, rel = {}, {}
    gp = np.gradient(P[:, PELVIS], axis=0)
    for l in "id":
        pie = np.nanmean(P[:, [TOB[l], DEDO[l]]], axis=1)
        gpie = np.gradient(pie, axis=0)
        vel[l] = np.linalg.norm(gpie, axis=1) * fps / h
        # velocidad del pie relativa a la pelvis (resta de vectores): con cámara que acompaña es la que importa
        rel[l] = np.linalg.norm(gpie - gp, axis=1) * fps / h
    out, ultimo = [], -10 ** 9
    for t in range(2, T - 2):
        for l in "id":
            o = "d" if l == "i" else "i"
            v = rel[l][t]
            if (np.isnan(v) or v < umbral_hs or vel[l][t] < np.nanmax(vel[l][t - 2:t + 3])
                    or t - ultimo < 0.5 * fps):
                continue
            # pie de apoyo: el otro pie apoyado en este instante o en los 2 fotogramas anteriores
            if not apoyo[o][max(0, t - 2):t + 1].any():
                continue
            a0 = max(0, t - int(0.4 * fps))
            r = ang[f"rodilla_{l}"][a0:t + 1]
            ta = a0 + int(np.nanargmax(r)) if np.any(~np.isnan(r)) else t
            frontal = vista[t] == "frontal"
            out.append(dict(
                tipo="golpeo", pierna=l, armado_s=round(ta / fps, 3), impacto_s=round(t / fps, 3),
                t_armado=ta, t_impacto=t, velocidad_pie_hs=round(float(v), 1),
                rodilla_armado=_v(ang[f"rodilla_{l}"], ta), cadera_armado=_v(ang[f"cadera_{l}"], ta),
                rodilla_impacto=_v(ang[f"rodilla_{l}"], t), cadera_impacto=_v(ang[f"cadera_{l}"], t),
                rodilla_apoyo_impacto=_v(ang[f"rodilla_{o}"], t),
                valgo_apoyo_impacto=_v(ang[f"valgo_{o}"], t) if frontal else float("nan"),
                tronco_impacto=_v(ang["tronco"], t), vista=str(vista[t])))
            ultimo = t
    return out


def aterrizajes(P, ang, apoyos, vista, altura, fps, vuelo_min_s: float = 0.2) -> list[dict]:
    T = len(P)
    h = float(np.nanmedian(altura))
    apoyo = _en_apoyo(apoyos, T)
    alguno = apoyo["i"] | apoyo["d"]
    pel_y = P[:, PELVIS, 1]
    out, t = [], 1
    while t < T:
        if alguno[t] or not alguno[t - 1]:
            t += 1
            continue
        u = t                                                             # t: despegue; u: primer fotograma con apoyo
        while u < T and not alguno[u]:
            u += 1
        if u >= T:
            break
        vuelo = (u - t) / fps
        seg = pel_y[t:u]
        subida = (pel_y[t - 1] - np.nanmin(seg)) / h if np.any(~np.isnan(seg)) else 0.0
        # comprobación extra: a mitad del vuelo los DOS pies deben estar claramente por encima del suelo del
        # aterrizaje (si no, es un hueco en la detección de apoyos, p. ej. durante un paneo rápido)
        pies_y = np.nanmax(P[:, [TOB["i"], TOB["d"], TALON["i"], TALON["d"], DEDO["i"], DEDO["d"]], 1], axis=1)
        mitad = (t + u) // 2
        pies_arriba = (pies_y[u] - pies_y[mitad]) / h if not np.isnan(pies_y[[u, mitad]]).any() else 0.0
        if vuelo_min_s <= vuelo <= 1.0 and subida > 0.04 and pies_arriba > 0.05:
            # primer apoyo de cada pie en el aterrizaje (hasta 0,3 s después; más tarde ya es otro paso)
            ini = {l: next((a for a, _ in apoyos[l] if u <= a <= u + 0.3 * fps), None) for l in "id"}
            dif_pies = (abs(ini["i"] - ini["d"]) / fps * 1000) if None not in ini.values() else float("nan")
            b = min(T, u + int(0.6 * fps))
            flex = np.nanmean([ang["rodilla_i"][u:b], ang["rodilla_d"][u:b]], axis=0)
            medible = np.any(~np.isnan(flex))
            tm = u + int(np.nanargmax(flex)) if medible else u
            frontal_ic, frontal_m = vista[u] == "frontal", vista[tm] == "frontal"
            out.append(dict(
                tipo="aterrizaje", contacto_s=round(u / fps, 3), flexion_max_s=round(tm / fps, 3) if medible else float("nan"), t_contacto=u,
                t_flexion_max=tm if medible else None, vuelo_ms=round(vuelo * 1000), subida_pelvis_rel=round(float(subida), 3),
                diferencia_pies_ms=dif_pies, tiempo_a_flexion_max_ms=round((tm - u) / fps * 1000) if medible else float("nan"),
                rodilla_contacto_i=_v(ang["rodilla_i"], u), rodilla_contacto_d=_v(ang["rodilla_d"], u),
                rodilla_max_i=_v(ang["rodilla_i"], tm), rodilla_max_d=_v(ang["rodilla_d"], tm),
                valgo_contacto_i=_v(ang["valgo_i"], u) if frontal_ic else float("nan"),
                valgo_contacto_d=_v(ang["valgo_d"], u) if frontal_ic else float("nan"),
                valgo_max_i=_v(ang["valgo_i"], tm) if frontal_m else float("nan"),
                valgo_max_d=_v(ang["valgo_d"], tm) if frontal_m else float("nan"),
                tronco_max=_v(ang["tronco"], tm), vista=str(vista[u])))
        t = u + 1
    return out
