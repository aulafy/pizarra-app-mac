"""Comprobación y corrección de la asignación de equipos con el color del torso de cada track (issue #3).

SigLIP + UMAP + KMeans mira el recorte entero del jugador. Con petos sobre la camiseta, de noche con focos o con
jugadores pequeños, los dos grupos que encuentra pueden no ser los equipos (cerca/lejos, luz/sombra) y todo acaba en un
equipo: posesión 100/0. Además, el árbitro (sin clase propia con el detector COCO) cae en uno de los dos.

Aquí, por track, se toma la mediana del color dominante del torso (la zona que cubre el peto) en Lab, con el brillo
rebajado (los focos lo cambian mucho; el tono y la saturación aguantan mejor) y:
  1. se agrupan los tracks por color en 3 grupos: los dos mayores son los equipos y el tercero, si es pequeño y está
     lejos de los dos, son árbitros u otros (sin equipo);
  2. se mide qué tal separa el color los equipos de SigLIP y los del color;
  3. se usa el reparto por color si el de SigLIP está muy desequilibrado o separa claramente peor.
No se adivinan equipos: si ningún reparto separa bien los colores, se deja el de SigLIP y se avisa.
"""
from __future__ import annotations

import cv2
import numpy as np

MIN_TRACKS = 6            # con menos tracks con color, no se toca nada
L_WEIGHT = 0.1           # peso del brillo frente al tono (a*, b*): sol y sombra cambian mucho el brillo
OUTLIER_MAX_SHARE = 0.2   # el grupo de árbitros/otros no puede tener más de este reparto de tracks
OUTLIER_MIN_DIST = 1.5    # … y debe estar al menos así de lejos de los equipos (en unidades de separación)
GOOD_SEPARATION = 2.0     # separación (distancia entre centros / dispersión) a partir de la que el reparto es claro
IMBALANCE = 0.8           # más de este reparto en un equipo = reparto sospechoso
NEUTRAL_CHROMA = 8.0      # croma (a*, b* respecto al gris) por debajo del que un grupo es «sin color»
MIN_DELTA = 15.0          # distancia mínima entre los colores de los dos equipos (Lab con L rebajado; ruido ≈ 5)


def torso_lab(torso: np.ndarray) -> np.ndarray | None:
    """Mediana Lab de los píxeles del torso que no son césped (ni casi negros por sombra). No es el «color dominante»
    de la interfaz: aquel elige un grupo y confunde el amarillo pálido con el blanco; la mediana de a*, b* conserva
    el tono aunque esté lavado por la luz o la compresión."""
    if torso is None or torso.size == 0 or torso.shape[1] < 4:
        return None
    lab = cv2.cvtColor(torso, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(float)
    hsv = cv2.cvtColor(torso, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    green = (hsv[:, 0] >= 35) & (hsv[:, 0] <= 85) & (hsv[:, 1] > 50)
    edge = cv2.cvtColor(np.concatenate([torso[:, :2], torso[:, -2:]], axis=1), cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(float)
    ref = np.median(edge, axis=0)                      # fondo del recorte (casi siempre hierba)
    near_bg = np.sqrt(((lab[:, 1:] - ref[1:]) ** 2).sum(1)) < 8
    keep = ~(green | near_bg)
    if keep.sum() < 20:
        keep = ~green
    if keep.sum() < 20:
        return None
    return np.median(lab[keep], axis=0)


def descriptor(colors_lab: list) -> np.ndarray | None:
    """Mediana del color del torso de un track (Lab, L rebajado)."""
    if not colors_lab:
        return None
    lab = np.median(np.stack(colors_lab), axis=0)
    return np.array([lab[0] * L_WEIGHT, lab[1], lab[2]])


def separation(X: np.ndarray, lab: np.ndarray) -> float:
    """Distancia entre los centros de los dos equipos dividida por la dispersión media dentro de cada uno."""
    a, b = X[lab == 0], X[lab == 1]
    if len(a) < 2 or len(b) < 2:
        return 0.0
    within = (np.linalg.norm(a - a.mean(0), axis=1).mean() + np.linalg.norm(b - b.mean(0), axis=1).mean()) / 2
    delta = float(np.linalg.norm(a.mean(0) - b.mean(0)))
    if delta < MIN_DELTA:                                 # dos grupos del mismo color: no es una separación real
        return 0.0
    return delta / max(within, 3.0)                       # 3: ruido mínimo de color


def _kmeans(X: np.ndarray, k: int, w: np.ndarray) -> np.ndarray:
    from sklearn.cluster import KMeans
    return KMeans(k, n_init=10, random_state=0).fit(X, sample_weight=w).labels_


def color_partition(X: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, float]:
    """Equipos por color: 0/1 equipos, -1 árbitros u otros. Devuelve (etiquetas, separación entre equipos)."""
    best = _kmeans(X, 2, w)
    best_sep = separation(X, best)
    if len(X) >= 8:
        l3 = _kmeans(X, 3, w)
        share = np.array([w[l3 == k].sum() for k in range(3)]) / w.sum()
        small = int(np.argmin(share))
        teams = [k for k in range(3) if k != small]
        lab = np.full(len(X), -1)
        lab[l3 == teams[0]], lab[l3 == teams[1]] = 0, 1
        sep = separation(X, lab)
        if share[small] <= OUTLIER_MAX_SHARE and sep > best_sep:
            c = [X[l3 == k].mean(0) for k in range(3)]
            within = np.mean([np.linalg.norm(X[l3 == k] - c[k], axis=1).mean() for k in teams])
            d = min(np.linalg.norm(c[small] - c[k]) for k in teams) / max(within, 3.0)
            if d >= OUTLIER_MIN_DIST:
                best, best_sep = lab, sep
        # Grupo neutro grande (sombras, ropa oscura de la grada, gente borrosa) y dos grupos con color claro: los equipos
        # son los de color aunque el neutro sea el mayor (7ec8: neutro 52 %, amarillo 26 %, rojo 21 %).
        c3 = [np.average(X[l3 == k], axis=0, weights=w[l3 == k]) for k in range(3)]
        chroma = [float(np.hypot(c[1] - 128, c[2] - 128)) for c in c3]
        neu = int(np.argmin(chroma))
        col = [k for k in range(3) if k != neu]
        if chroma[neu] < NEUTRAL_CHROMA and min(chroma[k] for k in col) > 2 * NEUTRAL_CHROMA:
            lab = np.full(len(X), -1)
            lab[l3 == col[0]], lab[l3 == col[1]] = 0, 1
            sep = separation(X, lab)
            if sep >= GOOD_SEPARATION:
                best, best_sep = lab, sep
    return best, best_sep


def refine(votes: dict, track_colors: dict, track_weight: dict | None = None) -> tuple[dict, dict]:
    """votes: {track: 0/1} de SigLIP. track_colors: {track: [Lab de torso_lab, …]}. Devuelve (votos finales, informe).
    En los votos finales, los árbitros/otros detectados por color se quitan (sin equipo)."""
    ids = [t for t in track_colors if descriptor(track_colors[t]) is not None]
    rep = dict(method="siglip", tracks_with_color=len(ids))
    if len(ids) < MIN_TRACKS:
        return votes, rep
    X = np.stack([descriptor(track_colors[t]) for t in ids])
    w = np.array([float((track_weight or {}).get(t, len(track_colors[t]))) for t in ids])
    lab_c, sep_c = color_partition(X, w)
    sig = np.array([votes.get(t, -1) for t in ids])
    known = sig >= 0
    sep_s = separation(X[known], sig[known]) if known.sum() >= 4 else 0.0
    imb_s = float(max((w[known] * (sig[known] == k)).sum() for k in (0, 1)) / max(w[known].sum(), 1e-9)) if known.any() else 1.0
    rep.update(siglip_separation=round(sep_s, 2), siglip_imbalance=round(imb_s, 2), color_separation=round(sep_c, 2))
    # si el color ha apartado un grupo neutro grande (más que el máximo de árbitros), SigLIP mezcla ese grupo con un
    # equipo: manda el color
    neutral_out = float(w[lab_c < 0].sum() / w.sum()) > OUTLIER_MAX_SHARE
    use_color = sep_c >= GOOD_SEPARATION and (imb_s > IMBALANCE or sep_c > 1.5 * sep_s or neutral_out)
    if not use_color:
        if max(sep_s, sep_c) < GOOD_SEPARATION:
            rep["warning"] = "los colores de los equipos no se distinguen bien: revisa la asignación"
        return votes, rep
    out = {t: v for t, v in votes.items() if t not in set(ids)}       # tracks sin color: se quedan con SigLIP
    # los nombres 0/1 del color se alinean con los de SigLIP (el que más coincida) para no cambiar por cambiar
    both = known & (lab_c >= 0)
    if both.any() and (sig[both] != lab_c[both]).mean() > 0.5:
        lab_c = np.where(lab_c >= 0, 1 - lab_c, lab_c)
    for t, l in zip(ids, lab_c):
        if l >= 0:
            out[t] = int(l)
    rep.update(method="color", others=int((lab_c < 0).sum()),
               agreement_with_siglip=round(float((sig[both] == lab_c[both]).mean()), 2) if both.any() else None)
    return out, rep
