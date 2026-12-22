"""Métricas de movimiento en 2D a partir de la pose Halpe26 de un jugador.

EXPERIMENTAL. Cifras orientativas sobre la técnica del gesto; no es un producto sanitario ni diagnostica nada.

Todo se mide en el PLANO DE LA IMAGEN. Los ángulos de flexión (rodilla, cadera, tobillo, tronco) solo se parecen a
los sagitales reales si la cámara ve al jugador de lado; el valgo (FPPA) solo tiene sentido si lo ve de frente o de
espaldas. Por eso se estima la vista en cada fotograma y cada métrica se marca como válida o no según la vista.

Convención: i = izquierda del jugador, d = derecha; y de la imagen crece hacia abajo.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import savgol_filter

# Índices Halpe26
HOM = {"i": 5, "d": 6}
CAD = {"i": 11, "d": 12}
ROD = {"i": 13, "d": 14}
TOB = {"i": 15, "d": 16}
DEDO = {"i": 20, "d": 21}
TALON = {"i": 24, "d": 25}
CUELLO, PELVIS = 18, 19
PIERNA = {"i": [11, 13, 15, 20, 22, 24], "d": [12, 14, 16, 21, 23, 25]}
BRAZO = {"i": [5, 7, 9], "d": [6, 8, 10]}
UMBRAL_CONF = 0.3


# ---------------------------------------------------------------- utilidades
def angulo(a, b, c) -> np.ndarray:
    """Ángulo en b (grados) entre b→a y b→c, vectorizado sobre el primer eje."""
    v1, v2 = a - b, c - b
    n = np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        cos = np.where(n > 1e-6, np.sum(v1 * v2, -1) / np.where(n > 1e-6, n, 1.0), np.nan)   # dos puntos iguales: sin ángulo
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def corregir_cambios_lado(pts: np.ndarray, conf: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """El modelo a veces intercambia la pierna izquierda y la derecha (sobre todo de perfil). Si intercambiarlas acerca
    el fotograma al anterior, se intercambian. Devuelve los puntos corregidos y cuántos fotogramas se tocaron."""
    P, C = pts.copy(), conf.copy()
    li, ld = PIERNA["i"], PIERNA["d"]
    n = 0
    for t in range(1, len(P)):
        a, b = P[t - 1], P[t]
        if np.isnan(a[li]).any() or np.isnan(b[li]).any():
            continue
        igual = np.nansum(np.linalg.norm(b[li] - a[li], axis=1) + np.linalg.norm(b[ld] - a[ld], axis=1))
        cruz = np.nansum(np.linalg.norm(b[ld] - a[li], axis=1) + np.linalg.norm(b[li] - a[ld], axis=1))
        if cruz < 0.6 * igual:
            P[t, li + ld], P[t, ld + li] = P[t, ld + li].copy(), P[t, li + ld].copy()
            C[t, li + ld], C[t, ld + li] = C[t, ld + li].copy(), C[t, li + ld].copy()
            n += 1
    return P, C, n


def suavizar(pts: np.ndarray, conf: np.ndarray, fps: float, hueco_max_s: float = 0.25):
    """Savitzky-Golay (orden 2, ventana ≈ 0,2 s) por coordenada. Rellena por interpolación los huecos cortos de baja
    confianza; los largos se quedan en NaN. Devuelve puntos suavizados y máscara de 'dato interpolado'."""
    P = pts.astype(float).copy()
    P[conf < UMBRAL_CONF] = np.nan
    T = len(P)
    ventana = max(5, int(round(0.2 * fps)) | 1)
    interp = np.zeros(P.shape[:2], bool)
    idx = np.arange(T)
    out = np.full_like(P, np.nan)
    for k in range(P.shape[1]):
        ok = ~np.isnan(P[:, k, 0])
        if ok.sum() < min(ventana, 3):                                    # tramo corto: basta con 3 muestras
            continue
        # huecos: interpolar solo si son cortos
        hueco = ~ok
        lleno = P[:, k].copy()
        for j in range(2):
            lleno[:, j] = np.interp(idx, idx[ok], P[ok, k, j])
        largos = np.zeros(T, bool)
        t = 0
        while t < T:
            if hueco[t]:
                u = t
                while u < T and hueco[u]:
                    u += 1
                if (u - t) / fps > hueco_max_s or t == 0 or u == T:
                    largos[t:u] = True
                t = u
            else:
                t += 1
        for j in range(2):
            out[:, k, j] = savgol_filter(lleno[:, j], ventana, 2, mode="interp")
        out[largos, k] = np.nan
        interp[:, k] = hueco & ~largos
    return out, interp


def _serie_suave(x: np.ndarray, fps: float) -> np.ndarray:
    ok = ~np.isnan(x)
    if ok.sum() < 7:
        return x
    v = max(5, int(round(0.15 * fps)) | 1)
    y = np.interp(np.arange(len(x)), np.flatnonzero(ok), x[ok])
    y = savgol_filter(y, v, 2, mode="interp")
    y[~ok] = np.nan
    return y


# ---------------------------------------------------------------- vista de la cámara
def estimar_vista(P: np.ndarray, fps: float = 25.0) -> np.ndarray:
    """Cociente anchura de hombros+caderas / altura del tronco: ≈0 de perfil, ≥0,5 de frente o de espaldas.
    Devuelve por fotograma 'lateral', 'oblicua' o 'frontal'."""
    anch = (np.abs(P[:, 5, 0] - P[:, 6, 0]) + np.abs(P[:, 11, 0] - P[:, 12, 0])) / 2
    alto = np.linalg.norm(P[:, CUELLO] - P[:, PELVIS], axis=1)
    r = _serie_suave(anch / (alto + 1e-9), fps)
    vista = np.where(r < 0.25, "lateral", np.where(r > 0.45, "frontal", "oblicua")).astype(object)   # sin truncar «desconocida»
    vista[np.isnan(r)] = "desconocida"
    return vista


# ---------------------------------------------------------------- ángulos
def angulos(P: np.ndarray, fps: float) -> dict[str, np.ndarray]:
    """Series por fotograma (grados). Flexiones positivas; tronco positivo = inclinado hacia donde avanza."""
    s = {}
    for l in "id":
        s[f"rodilla_{l}"] = 180 - angulo(P[:, CAD[l]], P[:, ROD[l]], P[:, TOB[l]])
        s[f"cadera_{l}"] = 180 - angulo(P[:, HOM[l]], P[:, CAD[l]], P[:, ROD[l]])
        # tobillo: ángulo pierna-pie menos 90° (≈ dorsiflexión +, flexión plantar −). El pie va de talón a dedo gordo.
        pie = P[:, DEDO[l]] - P[:, TALON[l]]
        s[f"tobillo_{l}"] = 90 - angulo(P[:, ROD[l]], P[:, TOB[l]], P[:, TOB[l]] + pie)
    # Dirección de avance: signo de la velocidad horizontal mediana de la pelvis (con cámara fija o que acompaña).
    vx = np.gradient(P[:, PELVIS, 0]) if len(P) > 1 else np.zeros(len(P))
    direccion = np.sign(np.nanmedian(vx)) or 1.0
    tr = P[:, CUELLO] - P[:, PELVIS]
    s["tronco"] = np.degrees(np.arctan2(tr[:, 0] * direccion, -tr[:, 1]))
    for l in "id":                                                        # valgo: FPPA con signo (+ = rodilla hacia dentro)
        cad, rod, tob = P[:, CAD[l]], P[:, ROD[l]], P[:, TOB[l]]
        otra = P[:, CAD["d" if l == "i" else "i"]]
        eje = tob - cad
        nrm = np.stack([-eje[:, 1], eje[:, 0]], 1)
        dist_rod = np.sum((rod - cad) * nrm, 1)
        dist_otra = np.sum((otra - cad) * nrm, 1)
        signo = np.sign(dist_rod * dist_otra)                             # mismo lado que la otra cadera = medial
        s[f"valgo_{l}"] = (180 - angulo(cad, rod, tob)) * signo
    # Valores fuera de rango posible = puntos del pie mal localizados: se descartan en lugar de mostrarlos.
    rangos = {"rodilla": (-15, 160), "cadera": (-40, 140), "tobillo": (-60, 50), "valgo": (-60, 60), "tronco": (-60, 80)}
    for k, v in s.items():
        lo, hi = rangos[k.split("_")[0]]
        v[(v < lo) | (v > hi)] = np.nan
    return {k: _serie_suave(v, fps) for k, v in s.items()}


# ---------------------------------------------------------------- apoyos
def detectar_apoyos(P: np.ndarray, altura_px: np.ndarray, fps: float) -> dict[str, list[tuple[int, int]]]:
    """Un pie está apoyado si su punto más bajo (talón, dedo, tobillo) está cerca del suelo local (el más bajo de los
    dos pies en una ventana de ~0,6 s) y casi no se mueve en vertical. Velocidades en alturas corporales por segundo,
    para no depender de la distancia a la cámara. Devuelve intervalos [inicio, fin) por pie."""
    T = len(P)
    h = np.where(np.isnan(altura_px), np.nanmedian(altura_px), altura_px)
    pie_y = {l: np.nanmax(P[:, [TOB[l], TALON[l], DEDO[l]], 1], axis=1) for l in "id"}
    suelo_inst = np.fmax(pie_y["i"], pie_y["d"])
    w = max(3, int(0.3 * fps))
    suelo = np.array([np.nanmax(suelo_inst[max(0, t - w):t + w + 1]) if not np.all(np.isnan(suelo_inst[max(0, t - w):t + w + 1])) else np.nan
                      for t in range(T)])
    out = {}
    for l in "id":
        y = pie_y[l]
        vy = np.abs(np.gradient(y)) * fps / h
        cerca = (suelo - y) / h < 0.06
        quieto = vy < 0.9
        m = cerca & quieto & ~np.isnan(y)
        # limpieza: cerrar huecos de 1 fotograma, quitar apoyos de < 2 fotogramas
        m2 = m.copy()
        for t in range(1, T - 1):
            if not m[t] and m[t - 1] and m[t + 1]:
                m2[t] = True
        iv, t = [], 0
        while t < T:
            if m2[t]:
                u = t
                while u < T and m2[u]:
                    u += 1
                if u - t >= 2:                                            # los cortados por el borde se filtran luego
                    iv.append((t, u))
                t = u
            else:
                t += 1
        out[l] = iv
    return out


def corregir_contacto_pie(P: np.ndarray, apoyos: dict) -> np.ndarray:
    """Idea tomada de los sistemas de captura con vídeo: durante un apoyo el pie no debe 'patinar' ni temblar. En 2D
    y con cámara que puede moverse, sustituimos la altura del pie en cada apoyo por un ajuste lineal (admite paneo
    lento). Solo afecta al dibujo y a la exportación, no a los ángulos."""
    Q = P.copy()
    for l, iv in apoyos.items():
        for (a, b) in iv:
            t = np.arange(a, b)
            for k in (TOB[l], TALON[l], DEDO[l], DEDO[l] + 2):
                for j in (0, 1):
                    y = Q[a:b, k, j]
                    ok = ~np.isnan(y)
                    if ok.sum() >= 2:
                        c = np.polyfit(t[ok], y[ok], 1)
                        Q[a:b, k, j] = np.polyval(c, t)
    return Q


# ---------------------------------------------------------------- resumen
def indice_asimetria(i: float, d: float) -> float:
    """Índice de simetría clásico: |I − D| / media × 100 (%)."""
    if any(np.isnan([i, d])) or (abs(i) + abs(d)) < 1e-6:
        return float("nan")
    return float(abs(i - d) / ((abs(i) + abs(d)) / 2) * 100)


def analizar(pts: np.ndarray, conf: np.ndarray, cajas: np.ndarray, fps: float) -> dict:
    T = len(pts)
    pts_c, conf_c, n_cambios = corregir_cambios_lado(pts, conf)
    P, interp = suavizar(pts_c, conf_c, fps)
    altura = cajas[:, 3] - cajas[:, 1]
    vista = estimar_vista(P, fps)
    ang = angulos(P, fps)
    apoyos = detectar_apoyos(P, altura, fps)
    P_dibujo = corregir_contacto_pie(P, apoyos)

    # confianza por articulación: mínima de los puntos implicados, 0 si interpolado
    def conf_art(ids):
        c = np.min(conf_c[:, ids], axis=1)
        return np.where(np.any(interp[:, ids], axis=1), 0.0, c)
    confs = {}
    for l in "id":
        confs[f"rodilla_{l}"] = conf_art([CAD[l], ROD[l], TOB[l]])
        confs[f"cadera_{l}"] = conf_art([HOM[l], CAD[l], ROD[l]])
        confs[f"tobillo_{l}"] = conf_art([ROD[l], TOB[l], TALON[l], DEDO[l]])
        confs[f"valgo_{l}"] = conf_art([CAD[l], ROD[l], TOB[l], CAD["d" if l == "i" else "i"]])   # el signo usa la otra cadera
    confs["tronco"] = conf_art([5, 6, 11, 12, 18, 19])

    lateral = np.isin(vista, ["lateral", "oblicua"])
    frontal = vista == "frontal"
    dur = T / fps

    # por apoyo: flexión de rodilla en el contacto inicial y máxima en el apoyo, valgo máx. si la vista es frontal
    por_pie = {}
    for l in "id":
        filas = []
        for (a, b) in apoyos[l]:
            if a == 0 or b >= T:                                          # cortado por el borde del tramo
                continue
            r = ang[f"rodilla_{l}"][a:b]
            v = np.where(frontal[a:b], ang[f"valgo_{l}"][a:b], np.nan)       # máximo frontal: solo fotogramas de frente
            filas.append(dict(
                inicio_s=round(a / fps, 3), fin_s=round(b / fps, 3), contacto_ms=round((b - a) / fps * 1000),
                rodilla_contacto=float(r[0]) if len(r) else np.nan,
                rodilla_max=float(np.nanmax(r)) if np.any(~np.isnan(r)) else np.nan,
                valgo_max=float(np.nanmax(v)) if frontal[a:b].mean() > 0.5 and np.any(~np.isnan(v)) else np.nan,
                vista=str(max(set(vista[a:b]), key=list(vista[a:b]).count)),
                confianza=float(np.nanmean(confs[f"rodilla_{l}"][a:b]))))
        por_pie[l] = filas

    def med(l, campo):
        x = [f[campo] for f in por_pie[l] if not np.isnan(f[campo])]
        return float(np.median(x)) if x else float("nan")

    def n_val(l, campo):                                                  # apoyos con ese dato medido de verdad
        return sum(not np.isnan(f[campo]) for f in por_pie[l])

    def media_serie(nombre, mascara):
        x = ang[nombre][mascara]
        return float(np.nanmean(x)) if np.any(~np.isnan(x)) else float("nan")

    filas_asim = []
    for etiqueta, campo, unidad in [("Tiempo de contacto", "contacto_ms", "ms"),
                                    ("Flexión de rodilla en el contacto", "rodilla_contacto", "°"),
                                    ("Flexión de rodilla máxima en apoyo", "rodilla_max", "°"),
                                    ("Ángulo frontal de rodilla máx. en apoyo", "valgo_max", "°")]:
        i, d = med("i", campo), med("d", campo)
        filas_asim.append(dict(metrica=etiqueta, unidad=unidad, izquierda=i, derecha=d, asimetria=indice_asimetria(i, d),
                               n_i=n_val("i", campo), n_d=n_val("d", campo)))
    for etiqueta, base in [("Flexión de cadera media (vista lateral)", "cadera"),
                           ("Flexión de rodilla media (vista lateral)", "rodilla")]:
        i, d = media_serie(f"{base}_i", lateral), media_serie(f"{base}_d", lateral)
        filas_asim.append(dict(metrica=etiqueta, unidad="°", izquierda=i, derecha=d, asimetria=indice_asimetria(i, d),
                               n_i=int((lateral & ~np.isnan(ang[f"{base}_i"])).sum()),
                               n_d=int((lateral & ~np.isnan(ang[f"{base}_d"])).sum())))

    contactos = sorted([a for l in "id" for (a, _) in apoyos[l] if a > 0])
    cadencia = float("nan")
    if len(contactos) >= 3:
        cadencia = (len(contactos) - 1) / ((contactos[-1] - contactos[0]) / fps) * 60

    piernas = [11, 12, 13, 14, 15, 16, 20, 21, 24, 25]
    conf_media = float(np.mean(conf_c[:, piernas]))
    altura_med = float(np.nanmedian(altura))
    avisos = []
    if altura_med < 300:
        avisos.append(f"El jugador mide ~{altura_med:.0f} px de alto (< 300 px): los ángulos tienen un error grande; "
                      "úsense solo como orientación.")
    if conf_media < 0.6:
        avisos.append(f"Confianza media de la pose en las piernas baja ({conf_media:.2f}).")
    if n_cambios > 0.05 * T:
        avisos.append(f"El modelo confundió izquierda y derecha en {n_cambios} fotogramas (corregidos por continuidad); "
                      "revisa el vídeo antes de fiarte de la asimetría.")
    if frontal.mean() < 0.2:
        avisos.append("Casi no hay fotogramas de frente o de espaldas: no se calcula el ángulo frontal de rodilla.")
    if lateral.mean() < 0.2:
        avisos.append("Casi no hay fotogramas de perfil: las flexiones en el plano sagital no son fiables.")
    if contactos and min(len(por_pie["i"]), len(por_pie["d"])) < 3:
        avisos.append(f"Pocos apoyos completos ({len(por_pie['i'])} izq., {len(por_pie['d'])} der.): la asimetría de los apoyos es muy "
                      "inestable; usa un clip más largo con carrera continua.")
    if not contactos and not any(apoyos[l] for l in "id"):
        avisos.append("No se detectaron apoyos: no hay cadencia ni tiempos de contacto.")
    elif not contactos:
        avisos.append("Los pies no despegan en todo el tramo: no hay cadencia ni tiempos de contacto.")

    from .fases import aterrizajes, golpeos                                # import local: fases importa este módulo
    gestos = golpeos(P, ang, apoyos, vista, altura, fps) + aterrizajes(P, ang, apoyos, vista, altura, fps)
    gestos.sort(key=lambda g: g.get("t_impacto", g.get("t_contacto", 0)))

    return dict(
        fps=fps, fotogramas=T, duracion_s=dur, altura_px=altura_med, conf_media_piernas=conf_media,
        cambios_lado=n_cambios, vista=vista.tolist(),
        reparto_vista={v: float(np.mean(vista == v)) for v in ["lateral", "oblicua", "frontal", "desconocida"]},
        series={k: v.tolist() for k, v in ang.items()}, confianza={k: v.tolist() for k, v in confs.items()},
        apoyos={l: [list(x) for x in v] for l, v in apoyos.items()}, por_pie=por_pie, asimetria=filas_asim,
        cadencia_ppm=cadencia, avisos=avisos, gestos=gestos, P=P, P_dibujo=P_dibujo)
