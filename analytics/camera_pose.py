"""Posición de la cámara a partir de una homografía imagen → campo (píxeles cuadrados, centro óptico centrado).

En una retransmisión la cámara principal no cambia de sitio (solo gira y hace zoom); las repeticiones salen de otras
cámaras (detrás de la portería, a ras de césped). Comparar la posición de cámara de cada fotograma con la de la
cámara principal distingue el juego en directo de las repeticiones.
"""
from __future__ import annotations

import numpy as np


def camera_center(Hi2f: np.ndarray, iw: float, ih: float, width: float) -> np.ndarray | None:
    """Centro de la cámara (x, y, altura) en metros, o None si la homografía no es la de una cámara física.
    Prueba también la orientación en espejo (y → W − y): con solo líneas no se sabe de qué banda está la cámara."""
    M = np.array([[1, 0, 0], [0, -1, width], [0, 0, 1.0]])
    for mir in (False, True):
        H = M @ Hi2f if mir else Hi2f
        try:
            Hf = np.linalg.inv(H)
        except np.linalg.LinAlgError:
            return None
        # signo: un punto del césped que se ve (abajo en el centro de la imagen) está DELANTE de la cámara. Antes se
        # suponía que la esquina (0, 0) lo está, y con la cámara mirando hacia el otro lado no había solución
        g = H @ np.array([iw / 2, 0.9 * ih, 1.0])
        if abs(g[2]) < 1e-12:
            continue
        g = g / g[2]
        if (Hf[2] @ g) < 0:
            Hf = -Hf
        A = Hf.copy(); A[0] -= iw / 2 * A[2]; A[1] -= ih / 2 * A[2]
        h1, h2 = A[:, 0], A[:, 1]
        # dos condiciones de una cámara real: ejes del campo perpendiculares y con la misma escala. Cada una se
        # degenera en un caso (p. ej. cámara mirando justo de frente a la banda): se combinan según lo bien
        # condicionada que esté cada una
        da = h1[2] * h2[2]; db = h2[2] ** 2 - h1[2] ** 2
        cand = []
        if abs(da) > 1e-12:
            fa = -(h1[0] * h2[0] + h1[1] * h2[1]) / da
            if fa > 0:
                cand.append((fa, abs(da)))
        if abs(db) > 1e-12:
            fb = (h1[0] ** 2 + h1[1] ** 2 - h2[0] ** 2 - h2[1] ** 2) / db
            if fb > 0:
                cand.append((fb, abs(db)))
        if not cand:
            continue
        f2 = sum(v * w for v, w in cand) / sum(w for _, w in cand)
        f = np.sqrt(f2); Ki = np.diag([1 / f, 1 / f, 1.0])
        r1, r2, t = Ki @ h1, Ki @ h2, Ki @ A[:, 2]
        lam = 2.0 / (np.linalg.norm(r1) + np.linalg.norm(r2))
        r1, r2, t = r1 * lam, r2 * lam, t * lam
        R = np.stack([r1, r2, np.cross(r1, r2)], axis=1)
        U, _, Vt = np.linalg.svd(R); R = U @ Vt
        C = -R.T @ t
        if C[2] > 0:
            if mir:
                C = np.array([C[0], width - C[1], C[2]])
            return C
    return None


# --- Posición de cámara de un partido amateur ------------------------------------------------------------------------
# Una cámara de grada, trípode, mástil o panorámica (Veo, Reeplayer...) gira y hace zoom pero NO cambia de sitio.
# Una calibración que pone la cámara a 25 m de su sitio, o dentro del campo, está mal aunque sus líneas parezcan
# encajar (en césped seco el detector ve «líneas» en la textura y una calibración mala puntúa 0,3-0,9). Comprobado a ojo
# en el Dia F11 (Reeplayer): a ≤ 6 m del sitio de la cámara las líneas caen sobre las reales; a ≥ 20 m, no.

POS_STEP_S = 0.5          # un fotograma clave cada medio segundo
POS_MIN_SHARE = 0.35      # con al menos este reparto alrededor de un sitio, la cámara se considera fija
POS_INSIDE_TOL_M = 4.0    # una cámara (con el error de estimación) puede salir hasta 4 m dentro del campo, no más
POS_Z = (1.0, 60.0)       # altura plausible: de un móvil a pie a una grada muy alta


def radius(C: np.ndarray, pitch) -> float:
    """Tolerancia de posición: el error de la estimación crece con la distancia al campo (va en la dirección de la
    mirada). 8 m como mínimo, 20 % de la distancia al centro del campo."""
    d = float(np.linalg.norm(np.asarray(C, float) - np.array([pitch.length / 2, pitch.width / 2, 0.0])))
    return max(8.0, 0.2 * d)


def plausible(C, pitch) -> bool:
    """Una cámara real está fuera del terreno de juego (o casi en la línea) y a una altura razonable."""
    if C is None:
        return False
    x, y, z = (float(v) for v in C)
    t = POS_INSIDE_TOL_M
    inside = t < x < pitch.length - t and t < y < pitch.width - t
    return (not inside) and POS_Z[0] <= z <= POS_Z[1]


def main_position(Cs: list, pitch) -> dict | None:
    """Sitio de la cámara: el grupo más denso de posiciones plausibles (no la mediana: si la mitad de las calibraciones
    son malas, la mediana cae en mitad del campo). None si no hay ningún grupo plausible."""
    pts = np.array([c for c in Cs if c is not None], float)
    if len(pts) < 10:
        return None
    cand = np.array([c for c in pts if plausible(c, pitch)])
    if not len(cand):
        return None
    if len(cand) > 400:
        cand = cand[np.linspace(0, len(cand) - 1, 400).astype(int)]
    best, best_n = None, 0
    for c in cand:
        n = int((np.linalg.norm(pts - c, axis=1) <= radius(c, pitch)).sum())
        if n > best_n:
            best, best_n = c, n
    near = pts[np.linalg.norm(pts - best, axis=1) <= radius(best, pitch)]
    C0 = np.median(near, axis=0)
    R = radius(C0, pitch)
    share = float((np.linalg.norm(pts - C0, axis=1) <= R).sum() / len(Cs))
    return dict(C=C0, R=R, share=share)


def position_gate(Hs: dict, iw: float, ih: float, pitch, fps: float, step_s: float = POS_STEP_S) -> tuple[set, dict]:
    """Fotogramas cuya calibración pone la cámara donde está de verdad. Cámara fija (≥ 35 % de las calibraciones en
    un mismo sitio plausible): vale si la cámara sale a ≤ R de ese sitio. Cámara que se mueve (móvil a pie): vale si
    la posición es plausible (fuera del campo, altura razonable). Una calibración que no corresponde a ninguna cámara
    física (sin solución) se decide por sus vecinos a ≤ 2 s. Los fotogramas intermedios valen si sus dos fotogramas
    clave valen."""
    frames = sorted(Hs)
    if not frames:
        return set(), dict(checked=0)
    step = max(1, int(step_s * fps))
    keys = []
    for f in frames:
        if not keys or f - keys[-1] >= step:
            keys.append(f)
    if keys[-1] != frames[-1]:
        keys.append(frames[-1])
    Cs = {f: camera_center(np.asarray(Hs[f], float), iw, ih, pitch.width) for f in keys}
    mp = main_position(list(Cs.values()), pitch)
    fixed = mp is not None and mp["share"] >= POS_MIN_SHARE
    state = {}
    for f, c in Cs.items():
        if c is None:
            state[f] = None
        elif fixed:
            state[f] = bool(np.linalg.norm(c - mp["C"]) <= mp["R"])
        else:
            state[f] = plausible(c, pitch)
    ks = sorted(state)
    lab = {}
    for i, f in enumerate(ks):
        if state[f] is not None:
            lab[f] = state[f]; continue
        prev = next((state[ks[j]] for j in range(i - 1, -1, -1) if state[ks[j]] is not None and f - ks[j] <= 2 * fps), None)
        nxt = next((state[ks[j]] for j in range(i + 1, len(ks)) if state[ks[j]] is not None and ks[j] - f <= 2 * fps), None)
        lab[f] = bool(prev) and bool(nxt) if prev is not None and nxt is not None else bool(prev or nxt)
    karr = np.array(ks)
    valid = set()
    for f in frames:
        j = int(np.searchsorted(karr, f))
        if j < len(karr) and karr[j] == f:
            if lab[f]:
                valid.add(f)
        elif 0 < j < len(karr) and lab[int(karr[j - 1])] and lab[int(karr[j])]:
            valid.add(f)
    info = dict(checked=len(ks), fixed=bool(fixed), no_solution=sum(1 for v in state.values() if v is None),
                kept_share=round(len(valid) / len(frames), 3))
    if mp is not None:
        info.update(position=[round(float(v), 1) for v in mp["C"]], radius_m=round(mp["R"], 1),
                    share=round(mp["share"], 3))
    return valid, info


def anchor_filter(homs, quality: dict, iw: float, ih: float, pitch) -> tuple[dict, dict | None]:
    """Quita peso a las anclas (calibraciones crudas que encajan con las líneas) que ponen la cámara fuera de su sitio:
    llevadas con el movimiento de cámara a sus vecinos, una sola ancla mala estropea varios segundos."""
    cols = [f"h{i}" for i in range(9)]
    good = homs[homs["frame"].map(lambda f: quality.get(int(f), 0.0) > 0)]
    if len(good) < 20:
        return quality, None
    Cs = {int(r.frame): camera_center(np.array([getattr(r, c) for c in cols], float).reshape(3, 3), iw, ih, pitch.width)
          for r in good.itertuples()}
    mp = main_position(list(Cs.values()), pitch)
    if mp is None or mp["share"] < POS_MIN_SHARE:
        return quality, None
    q = dict(quality)
    dropped = 0
    for f, c in Cs.items():
        if c is None or np.linalg.norm(c - mp["C"]) > mp["R"]:
            q[f] = 0.0; dropped += 1
    return q, dict(position=[round(float(v), 1) for v in mp["C"]], radius_m=round(mp["R"], 1), dropped=dropped,
                   kept=len(Cs) - dropped)
