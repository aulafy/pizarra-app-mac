"""Control automático de la calidad de la calibración: ¿caen las líneas del campo proyectadas sobre las líneas
blancas reales del césped?

En N fotogramas repartidos con calibración: se detectan los trazos blancos de la imagen (fixedcal.line_pixels), se
proyectan las líneas del campo del perfil (segments_for) con la homografía inversa, y se mide qué parte de los
puntos proyectados visibles cae a menos de TOL píxeles de un trazo real. Puntuación = mediana entre fotogramas.

Esa puntuación sola engaña: la dominan las líneas largas (dio «buena» a una calibración con 7 m de error) y en césped
seco o con textura un campo puesto al azar ya acierta el 40 %. Por eso la ETIQUETA sale de la «ventaja»:
  - acierto por marca (cada línea, el círculo y las medialunas pesan igual), y
  - cuánto mejora al mismo campo movido unos metros, de 0 (como al azar) a 1 (perfecto).
  - ventaja ≥ GOOD_ADV: buena · entre BAD_ADV y GOOD_ADV: dudosa · < BAD_ADV: mala (proponer calibrar a mano).
No necesita etiquetas: sirve para cualquier vídeo nuevo.
"""
from __future__ import annotations

import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .fixedcal import line_pixels, segments_for

GOOD_ADV, BAD_ADV = 0.40, 0.15
MARCAS_ADV = 0.30         # con el campo marcado a mano y todo lo demás en regla (con_marcas)
N_FRAMES = 16
HILOS = min(6, os.cpu_count() or 1)


def _samples(pitch, step=0.5):
    pts = []
    for ax, val, a, b in segments_for(pitch):
        s = np.arange(a, b + 1e-6, step)
        pts.append(np.c_[np.full_like(s, val), s] if ax == "x" else np.c_[s, np.full_like(s, val)])
    return np.vstack(pts).astype(np.float32)


def _markings(pitch, step=0.5) -> list[np.ndarray]:
    """Cada marca pintada por separado: líneas, círculo central y medialunas."""
    out = []
    for ax, val, a, b in segments_for(pitch):
        s = np.arange(a, b + 1e-6, step)
        out.append(np.c_[np.full_like(s, val), s] if ax == "x" else np.c_[s, np.full_like(s, val)])
    R, ps, L, W = pitch.centre_radius, pitch.penalty_spot, pitch.length, pitch.width
    if R > 0:
        t = np.arange(0, 2 * np.pi, step / R)
        out.append(np.c_[L / 2 + R * np.cos(t), W / 2 + R * np.sin(t)])
        if 0 < pitch.box_depth and abs(pitch.box_depth - ps) < R:
            a = np.arccos((pitch.box_depth - ps) / R); t = np.arange(-a, a, step / R)
            out += [np.c_[ps + R * np.cos(t), W / 2 + R * np.sin(t)], np.c_[L - ps - R * np.cos(t), W / 2 + R * np.sin(t)]]
    return out


def _by_marking(tree, project, marks, w, h, tol) -> float | None:
    """Acierto medio por marca: cada una de las que se ven con algo de longitud cuenta lo mismo."""
    hits = []
    for m in marks:
        q = project(m)
        q = q[np.isfinite(q).all(axis=1)]
        q = q[(q[:, 0] >= 0) & (q[:, 0] < w) & (q[:, 1] >= 0.15 * h) & (q[:, 1] < h)]
        if len(q) < 6 or np.hypot(*np.diff(q, axis=0).T).sum() < 60 * h / 1080:
            continue
        hits.append(float((tree.query(q)[0] <= tol).mean()))
    return float(np.mean(hits)) if hits else None


def advantage(img: np.ndarray, project, pitch) -> float | None:
    """Ventaja sobre el azar (0-1) de una calibración en un fotograma. `project`: metros → píxeles (NaN si no se ve)."""
    from .refine import pitch_mask, set_line_color
    h, w = img.shape[:2]
    set_line_color(getattr(pitch, "line_color", "white"))
    px = line_pixels(img, max_pts=40000, subpixel=False)
    if len(px):
        px = px[pitch_mask(img)[px[:, 1].astype(int).clip(0, h - 1), px[:, 0].astype(int).clip(0, w - 1)] > 0]
    return ventaja_puntos(px, w, h, project, pitch)


def ventaja_puntos(px: np.ndarray, w: int, h: int, project, pitch) -> float | None:
    """La misma ventaja con los píxeles de línea ya detectados."""
    if len(px) < 30:
        return None
    tree, tol, marks = cKDTree(px), max(4.0, 8.0 * h / 1080), _markings(pitch)
    s = _by_marking(tree, project, marks, w, h, tol)
    if s is None:
        return None
    centre, null = np.array([pitch.length / 2, pitch.width / 2]), []
    for k in range(8):                                 # el mismo campo, movido 4-8 m y algo mayor o menor
        t, r, z = 2 * np.pi * (k + 0.5) / 8, 4.0 + 4.0 * (k * 3 % 8) / 7, 1.08 if k % 2 else 0.93
        shift = r * np.array([np.cos(t), np.sin(t)])
        n = _by_marking(tree, project, [(m - centre) * z + centre + shift for m in marks], w, h, tol)
        if n is not None:
            null.append(n)
    if not null:
        return None
    base = float(np.mean(null))
    return float(np.clip((s - base) / max(1 - base, 0.05), 0, 1))


def _projector(H_img2field, pitch):
    Hi = np.linalg.inv(H_img2field)
    side = np.sign(Hi[2] @ np.array([pitch.length / 2, pitch.width / 2, 1.0])) or 1.0

    def project(P):
        q = np.c_[P, np.ones(len(P))] @ Hi.T
        w = np.where(q[:, 2] * side > 1e-12, q[:, 2], np.nan)      # detrás de la cámara: no se ve
        return q[:, :2] / w[:, None]
    return project


def _camera_projector(cam):
    def project(P):
        q = np.full((len(P), 2), np.nan); see = cam.in_view(P)
        if see.any():
            q[see] = cam.field_to_image(P[see])
        return q
    return project


def score_frame(img: np.ndarray, H_img2field: np.ndarray, pitch) -> float | None:
    try:
        Hi = np.linalg.inv(H_img2field)
    except np.linalg.LinAlgError:
        return None
    P = _samples(pitch)
    q = cv2.perspectiveTransform(P.reshape(-1, 1, 2), Hi).reshape(-1, 2)
    return _score_projected(img, q, pitch)


def recorre(video: Path, keys: list[int], puntua, hilos: int = HILOS) -> dict:
    """{fotograma: puntua(imagen, fotograma)} de los fotogramas `keys` (en orden creciente). El vídeo se lee una vez y en orden; las
    cuentas se reparten entre hilos: en un partido entero son más de 11.000 fotogramas, y de uno en uno, una hora."""
    cap = cv2.VideoCapture(str(video))
    out, cola, cur, ok = {}, deque(), -1, False
    try:
        with ThreadPoolExecutor(hilos) as ex:
            for f in keys:
                while cur < f:
                    ok = cap.grab(); cur += 1
                    if not ok:
                        break
                if not ok:
                    break
                ok2, img = cap.retrieve()
                if not ok2:
                    continue
                cola.append((f, ex.submit(puntua, img, f)))
                if len(cola) >= 2 * hilos:                # sin llenar la memoria de imágenes
                    g, r = cola.popleft(); out[g] = r.result()
            for g, r in cola:
                out[g] = r.result()
    finally:
        cap.release()
    return out


def score_fixed_frame(img: np.ndarray, cam, pitch) -> float | None:
    """Control con cámara fija incluyendo distorsión radial y puntos delante de cámara."""
    points = _samples(pitch)
    visible = cam.in_view(points)
    if not visible.any():
        return None
    return _score_projected(img, cam.field_to_image(points[visible]), pitch)


def _score_projected(img: np.ndarray, q: np.ndarray, pitch) -> float | None:
    h, w = img.shape[:2]
    vis = np.isfinite(q).all(axis=1) & (q[:, 0] >= 0) & (q[:, 0] < w) & (q[:, 1] >= 0.15 * h) & (q[:, 1] < h)   # fuera la grada de arriba
    if vis.sum() < 40:
        return None
    from .refine import set_line_color
    set_line_color(getattr(pitch, "line_color", "white"))
    px = line_pixels(img, max_pts=40000, subpixel=False)
    # solo trazos sobre el césped (la grada y los anuncios también tienen "líneas" blancas)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    from .refine import pitch_mask
    grass = pitch_mask(img)                              # color del césped de este vídeo (también seco o marrón)
    if len(px):
        xi, yi = px[:, 0].astype(int).clip(0, w - 1), px[:, 1].astype(int).clip(0, h - 1)
        px = px[grass[yi, xi] > 0]
    if len(px) < 30:
        return 0.0
    tol = max(4.0, 8.0 * h / 1080)                     # ~8 px en 1080p: el trazo mide 4-10 px
    d, _ = cKDTree(px).query(q[vis], distance_upper_bound=tol * 3)
    return float((d <= tol).mean())


def check(video: Path, homs: dict, pitch, n_frames: int = N_FRAMES, camera=None) -> dict:
    """homs: {frame: H imagen→campo}. Devuelve {score, label, frames}."""
    frames = sorted(homs)
    if not frames:
        return dict(score=None, label="sin_calibracion", frames=0)
    pick = [frames[int(i)] for i in np.linspace(0, len(frames) - 1, min(n_frames, len(frames)))]
    cap = cv2.VideoCapture(str(video))
    scores, per, adv = [], [], []
    for f in pick:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(f)); ok, img = cap.read()
        if not ok:
            continue
        s = score_fixed_frame(img, camera, pitch) if camera is not None else score_frame(img, np.asarray(homs[f], float), pitch)
        if s is not None:
            scores.append(s); per.append((int(f), round(float(s), 3)))
            try:
                a = advantage(img, _camera_projector(camera) if camera is not None else
                              _projector(np.asarray(homs[f], float), pitch), pitch)
            except np.linalg.LinAlgError:
                a = 0.0
            if a is not None:
                adv.append((int(f), a))
    cap.release()
    if not scores:
        return dict(score=None, label="sin_lineas", frames=0)
    sc = float(np.median(scores))
    if not adv:
        return dict(score=round(sc, 3), label="sin_lineas", frames=len(scores), per_frame=per)
    v = float(np.median([a for _, a in adv]))
    label = "buena" if v >= GOOD_ADV else "dudosa" if v >= BAD_ADV else "mala"
    worst = [f for f, a in sorted(adv, key=lambda x: x[1]) if a < GOOD_ADV][:4]   # dónde marcar puntos primero
    return dict(score=round(sc, 3), advantage=round(v, 3), label=label, frames=len(scores), per_frame=per,
                worst=sorted(worst))


def con_marcas(chk: dict, calibracion: dict | None, plausible: dict | None = None) -> dict:
    """Nota de un campo colocado con imágenes marcadas. Las líneas borrosas bajan la ventaja aunque el campo esté bien:
    c438 sale con 0,38 y el error medido en imágenes que no se usaron es de 0,3–0,8 m. Pasa de «dudosa» a «buena» solo si
    coinciden todas las pruebas: líneas (≥ MARCAS_ADV), puntos marcados, fondo seguido en casi todo el vídeo y jugadores
    dentro del campo. Una «mala» sigue siendo mala."""
    c, pl = calibracion or {}, plausible or {}
    if chk.get("label") != "dudosa" or c.get("method") != "marcas" or (chk.get("advantage") or 0) < MARCAS_ADV:
        return chk

    def entre(v, a, b):                                      # sin dato, o NaN: no vale como prueba
        return v is not None and a <= v <= b
    prueba = entre(c.get("anchors"), 2, 999) and entre(c.get("marks_px"), 0, 4) and entre(c.get("background_px"), 0, 1) \
        and entre(c.get("confirmed"), .95, 1) and entre(c.get("coverage"), .95, 1) \
        and (pl.get("checked") or 0) >= 10 and entre(pl.get("implausible_share"), 0, .05)
    return chk if not prueba else dict(chk, label="buena", label_lines="dudosa",
                                  reason="las imágenes marcadas, el fondo y las líneas coinciden")
