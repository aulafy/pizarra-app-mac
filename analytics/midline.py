"""Experimental. Contraste de una proyección con la raya larga del primer plano."""
import cv2
import numpy as np


def foreground_stripe(image, max_drift=144):
    """Busca una única franja clara persistente, sin consultar la homografía.

    Devuelve dos puntos (x,y) en píxeles originales. No distingue por sí sola
    la línea central de otras marcas del campo.
    """
    h, w = image.shape[:2]
    frame = cv2.resize(image, (960, 540), interpolation=cv2.INTER_AREA)
    ys = np.arange(206, 520, 3)
    # El canal más oscuro también sube al pasar de hierba a pintura blanca.
    v = cv2.GaussianBlur(frame.min(axis=2).astype(np.float32), (5, 5), 1.2)[ys]
    contrast = np.zeros_like(v)
    for k in (6, 11):
        ridge = v[:, k:-k] - np.maximum(v[:, :-2*k], v[:, 2*k:])
        np.maximum(contrast[:, k:-k], ridge, out=contrast[:, k:-k])
    # Limitar el voto de camisetas y otros objetos muy brillantes.
    votes = np.clip((contrast - 3) / 10, 0, 1)
    xs = np.arange(960)
    rows = np.arange(len(ys))[:, None]
    best = np.zeros(960)
    drift = np.zeros(960, dtype=int)
    for d in range(-max_drift, max_drift+1, 3):
        positions = xs + np.rint((ys[:, None]-360) * d / 300).astype(int)
        score = votes[rows, positions.clip(0, 959)].mean(axis=0)
        drift[score > best] = d
        best = np.maximum(best, score)
    x = best.argmax()
    if best[x] < .24 or best[np.abs(xs-x) > 15].max() > .78*best[x]:
        return None
    local = x + np.rint((ys-360)*drift[x]/300).astype(int)[:, None] + np.arange(-4, 5)
    peaks = votes[rows, local.clip(0, 959)]
    good = peaks.max(axis=1) > .3
    if any(b.mean() < .18 for b in np.array_split(good, 3)):
        return None
    centers = (peaks * local).sum(axis=1) / np.maximum(peaks.sum(axis=1), 1e-6)
    slope, offset = np.polyfit(ys[good], centers[good], 1)
    return np.array([[(offset+slope*y+.5)*w/960-.5, (y+.5)*h/540-.5] for y in (220, 500)])


def compare_midline(stripe, H, length, image_width):
    """Diagnóstico solo para planos con línea central identificada."""
    if stripe is None or H is None:
        return None
    a, b, c = np.array([1., 0., -length/2]) @ np.asarray(H).reshape(3, 3)
    if not np.isfinite([a,b,c]).all() or abs(a) < 1e-10:
        return None
    errors = abs(stripe[:, 0] + (b*stripe[:, 1]+c)/a)
    worst = float(errors.max())
    return dict(max_px=worst, aligned=worst <= image_width/120)


def align_midline(stripe, H, length, size):
    """Candidato experimental para plano central confirmado. Conserva la ordenada.

    El cambio horizontal es afín en y. Una sola raya no determina la escala
    ni la perspectiva. Comprobar otras marcas antes de utilizar el resultado.
    """
    if H is None or stripe is None:
        return None
    w, h = size
    points = np.asarray(stripe, dtype=float)
    matrix = np.asarray(H, dtype=float).reshape(3, 3)
    if (points.shape != (2, 2) or not np.isfinite(points).all()
            or not np.isfinite(matrix).all() or np.linalg.matrix_rank(matrix) < 3
            or w <= 0 or h <= 0 or length <= 0 or not np.isfinite(length)
            or np.any(points < 0) or np.any(points >= [w, h])):
        return None
    a, b, c = np.array([1., 0., -length/2]) @ matrix
    dy = points[1, 1] - points[0, 1]
    if abs(a) < 1e-10 or abs(dy) < .35*h:
        return None
    delta = -(b*points[:, 1]+c)/a - points[:, 0]
    slope = (delta[1]-delta[0])/dy
    offset = delta[0]-slope*points[0, 1]
    if max(abs(offset), abs(offset+slope*h)) > .08*w:
        return None
    return matrix @ np.array([[1., slope, offset], [0., 1., 0.], [0., 0., 1.]])
