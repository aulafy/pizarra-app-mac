"""Retransmisiones con la imagen reducida en una ventana (squeeze-back: alineaciones a un lado, anuncios abajo).

El detector y la calibración trabajan sobre el fotograma entero: con la imagen encogida y rodeada de gráficos fallan.
Se localiza la ventana de vídeo en directo por sus dos bordes rectos interiores (la ventana es 16:9 y va pegada a una
esquina; el resto es grafismo plano). No sirve buscarla por el césped: cuando la cámara enseña la grada cercana, la
ventana no acaba en hierba. Una vez encontrada, en los fotogramas siguientes basta con comprobar que sus bordes siguen
ahí. Por tramos con la misma ventana, se recorta y se amplía a tamaño completo. El vídeo resultante es el que se
analiza y se ve en la web.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import cv2
import numpy as np

STEP_S = 1.0
MIN_INSET_S = 4.0


def _edge_maps(img: np.ndarray):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    ex = (np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)) > 40).astype(np.uint8)
    ey = (np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)) > 40).astype(np.uint8)
    ex = cv2.dilate(ex, np.ones((1, 3), np.uint8)); ey = cv2.dilate(ey, np.ones((3, 1), np.uint8))
    H, W = g.shape
    cx = np.vstack([np.zeros((1, W), np.int32), np.cumsum(ex, 0, dtype=np.int32)])   # columnas, acumulado por filas
    cy = np.hstack([np.zeros((H, 1), np.int32), np.cumsum(ey, 1, dtype=np.int32)])   # filas, acumulado por columnas
    return cx, cy


def _corner_boxes(W: int, H: int, w: np.ndarray, corner: str):
    """Ventana de ancho w (16:9 como el fotograma) pegada a una esquina: caja y la columna/fila de sus bordes
    interiores (los que dan al grafismo)."""
    h = np.round(w * H / W).astype(int)
    if corner == "TR":
        x0, y0, x1, y1 = W - w, 0 * w, 0 * w + W, h; vc, hr = x0, y1
    elif corner == "TL":
        x0, y0, x1, y1 = 0 * w, 0 * w, w, h; vc, hr = x1, y1
    elif corner == "BR":
        x0, y0, x1, y1 = W - w, H - h, 0 * w + W, 0 * w + H; vc, hr = x0, y0
    else:
        x0, y0, x1, y1 = 0 * w, H - h, w, 0 * w + H; vc, hr = x1, y0
    return x0, y0, x1, y1, np.clip(vc, 10, W - 11), np.clip(hr, 10, H - 11)


def edge_score(cx, cy, box_edges):
    """Continuidad de los dos bordes interiores (fracción de su longitud con borde fuerte), menos la mitad de la de
    líneas paralelas a 5-9 px: un borde de ventana es una línea recta aislada; en la grada hay bordes por todas partes."""
    x0, y0, x1, y1, vc, hr = box_edges
    def vf(c): return (cx[y1, c] - cx[y0, c]) / np.maximum(1, y1 - y0)
    def hf(r): return (cy[r, x1] - cy[r, x0]) / np.maximum(1, x1 - x0)
    v = np.maximum.reduce([vf(vc + d) for d in (-1, 0, 1)])
    hh = np.maximum.reduce([hf(hr + d) for d in (-1, 0, 1)])
    vn = np.maximum(np.mean([vf(vc + d) for d in (5, 7, 9)], 0), np.mean([vf(vc - d) for d in (5, 7, 9)], 0))
    hn = np.maximum(np.mean([hf(hr + d) for d in (5, 7, 9)], 0), np.mean([hf(hr - d) for d in (5, 7, 9)], 0))
    raw = np.minimum(v, hh)
    return raw, np.minimum(v - 0.5 * vn, hh - 0.5 * hn)


RAW_MIN, SCORE_MIN = 0.85, 0.5
INSET = 3                                                # px hacia dentro: el filo del grafismo no entra en el recorte


def window_of(img: np.ndarray) -> tuple[int, int, int, int] | None:
    """(x0, y0, x1, y1) de la ventana de vídeo si la imagen está encogida en una esquina; None si ocupa todo el
    fotograma. Se busca por los bordes rectos de la ventana (no por el césped: abajo puede verse la grada)."""
    H, W = img.shape[:2]
    cx, cy = _edge_maps(img)
    ws = np.arange(int(0.45 * W), int(0.95 * W), 2)
    best = None
    for corner in ("TR", "TL", "BR", "BL"):
        be = _corner_boxes(W, H, ws, corner)
        raw, sc = edge_score(cx, cy, be)
        sc = np.where(raw >= RAW_MIN, sc, -1)
        i = int(np.argmax(sc))
        if sc[i] >= SCORE_MIN and (best is None or sc[i] > best[0]):
            best = (float(sc[i]), corner, tuple(int(b[i]) for b in be[:4]))
    if best is None:
        return None
    corner, (x0, y0, x1, y1) = best[1], best[2]
    # la ventana tiene que ser un plano de juego: con césped dentro
    hsv = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    if (cv2.inRange(hsv, (30, 40, 40), (90, 255, 255)) > 0).mean() < 0.2:
        return None
    return (x0 + (INSET if corner in ("TR", "BR") else 0), y0 + (INSET if corner in ("BR", "BL") else 0),
            x1 - (INSET if corner in ("TL", "BL") else 0), y1 - (INSET if corner in ("TR", "TL") else 0))


def still_there(img: np.ndarray, win: tuple[int, int, int, int]) -> bool:
    """¿Sigue la misma ventana? (umbral más bajo que para encontrarla: solo se comprueban sus dos bordes)."""
    H, W = img.shape[:2]
    cx, cy = _edge_maps(img)
    x0, y0, x1, y1 = win
    for corner in ("TR", "TL", "BR", "BL"):
        w = np.array([x1 - x0 + INSET])
        be = _corner_boxes(W, H, w, corner)
        if max(abs(int(be[0][0]) - x0), abs(int(be[2][0]) - x1)) <= INSET + 2 and \
                max(abs(int(be[1][0]) - y0), abs(int(be[3][0]) - y1)) <= INSET + 2:
            raw, sc = edge_score(cx, cy, be)
            return bool(raw[0] >= 0.6 and sc[0] >= 0.3)
    return False


def plan(video: Path) -> tuple[list, dict]:
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25; n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, int(STEP_S * fps))
    wins, cur, last = [], -1, None
    for f in range(0, n, step):
        while cur < f:
            if not cap.grab():
                break
            cur += 1
        ok, img = cap.retrieve()
        w = window_of(img) if ok else None
        if w is None and ok and last is not None and still_there(img, last):
            w = last
        wins.append(w)
        last = w or last
    # suavizar: mediana de 5 muestras por coordenada; None si la mayoría es None
    sm = []
    for i in range(len(wins)):
        nb = [w for w in wins[max(0, i - 2):i + 3]]
        real = [w for w in nb if w is not None]
        sm.append(tuple(int(np.median([w[k] for w in real])) for k in range(4)) if len(real) > len(nb) / 2 else None)
    # la retransmisión usa siempre la misma ventana: las que se parecen a la más habitual se ajustan a ella
    real = [w for w in sm if w is not None]
    if real:
        mode = tuple(int(np.median([w[k] for w in real])) for k in range(4))
        sm = [mode if (w is not None and np.max(np.abs(np.subtract(w, mode))) <= 30) else w for w in sm]
    segs = []                                            # (frame inicial, frame final, ventana o None)
    for i, w in enumerate(sm):
        f0 = i * step
        if segs and (segs[-1][2] is None) == (w is None) and (w is None or np.max(np.abs(np.subtract(w, segs[-1][2]))) <= 12):
            segs[-1][1] = f0 + step - 1
        else:
            segs.append([f0, f0 + step - 1, w])
    segs = [s for s in segs if s[2] is None or (s[1] - s[0] + 1) >= MIN_INSET_S * fps] or [[0, n - 1, None]]
    segs[-1][1] = n - 1
    inset = sum(s[1] - s[0] + 1 for s in segs if s[2] is not None)
    return segs, dict(frames=n, fps=fps, inset_share=round(inset / max(1, n), 3), segments=len(segs))


def rewrite(video: Path, segs: list, out: Path) -> None:
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                          "-r", f"{fps}", "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                          "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
    k, f = 0, 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        while k < len(segs) - 1 and f > segs[k][1]:
            k += 1
        w = segs[k][2]
        if w is not None:
            x0, y0, x1, y1 = w
            img = cv2.resize(img[y0:y1, x0:x1], (W, H), interpolation=cv2.INTER_CUBIC)
        p.stdin.write(img.tobytes())
        f += 1
    p.stdin.close(); p.wait()
