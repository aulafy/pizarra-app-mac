"""Retransmisión con la imagen encogida: se encuentra la ventana por sus bordes rectos aunque abajo no haya césped
(grada), y una imagen normal (con grada llena de bordes) no da ventana."""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analytics.squeeze import window_of, still_there  # noqa: E402

rng = np.random.default_rng(1)
W, H = 1920, 1080


def scene(w, h):
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = (40, 140, 60)                                         # césped
    g = int(h * 0.35)
    img[:g] = rng.integers(0, 255, (g, w, 3), dtype=np.uint8)      # grada: textura con bordes por todas partes
    img[int(h * 0.85):] = rng.integers(0, 255, (h - int(h * 0.85), w, 3), dtype=np.uint8)   # grada cercana abajo
    cv2.line(img, (0, int(h * 0.6)), (w, int(h * 0.55)), (230, 230, 230), 3)
    return img


full = scene(W, H)
assert window_of(full) is None, "una imagen normal no es una ventana"
win_w = 1460; win_h = round(win_w * 9 / 16)
sq = np.full((H, W, 3), (90, 30, 70), np.uint8)                    # grafismo plano (alineaciones, anuncios)
sq[:win_h, W - win_w:] = cv2.resize(scene(W, H), (win_w, win_h))
cv2.putText(sq, "LIVERPOOL", (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
w = window_of(sq)
assert w is not None, "no encuentra la ventana"
x0, y0, x1, y1 = w
assert abs(x0 - (W - win_w)) <= 6 and y0 == 0 and x1 == W and abs(y1 - win_h) <= 6, w
assert still_there(sq, w) and not still_there(full, w)
print("ok", w)
