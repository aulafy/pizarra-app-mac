"""Marcador: con un grafismo dibujado (como el de la Premier: abreviaturas, resultado con el logotipo entre los
números y reloj debajo), el OCR del sistema da equipos, resultado y reloj; y el lado de cada equipo sale del color de
los recuadros o, si son iguales, de los colores de club. Solo macOS (Apple Vision)."""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analytics.scoreboard import CLUB_COLORS, _hex_bgr, _side, read_board  # noqa: E402


def frame(score=(1, 1), clock="32:10", left=(40, 40, 200), right=(120, 40, 20)):
    img = np.zeros((720, 1280, 3), np.uint8); img[:] = (60, 140, 70)
    cv2.rectangle(img, (60, 40), (160, 80), left, -1); cv2.rectangle(img, (240, 40), (340, 80), right, -1)
    cv2.rectangle(img, (160, 40), (240, 80), (90, 20, 70), -1); cv2.rectangle(img, (160, 80), (240, 108), (90, 20, 70), -1)
    f = cv2.FONT_HERSHEY_DUPLEX
    cv2.putText(img, "ARS", (75, 70), f, 0.9, (255, 255, 255), 2); cv2.putText(img, "CHE", (255, 70), f, 0.9, (255, 255, 255), 2)
    cv2.putText(img, str(score[0]), (167, 72), f, 1.0, (255, 255, 255), 2); cv2.putText(img, str(score[1]), (215, 72), f, 1.0, (255, 255, 255), 2)
    cv2.circle(img, (200, 60), 9, (200, 200, 255), -1)                       # "logotipo" entre los números
    cv2.putText(img, clock, (168, 102), f, 0.6, (255, 255, 255), 1)
    return img


r = read_board(frame(), (50, 30, 350, 115))
assert r.get("teams") == ("ARS", "CHE"), r
assert r.get("clock") == 32 * 60 + 10, r
assert r.get("score") == (1, 1), r
# lado por color de recuadro: ARS rojo = A (rojo), CHE azul = B (azul)
kits = {"A": "#b50600", "B": "#002060"}
side, conf = _side(np.array(r["colors"][0]), np.array(r["colors"][1]), kits)
assert side == "A" and conf >= 0.15, (side, conf, r["colors"])
# recuadros iguales (morado) → por colores de club: LIV rojo frente a MCI celeste, con City de lima y Liverpool de rojo
side, conf = _side(_hex_bgr(CLUB_COLORS["LIV"]), _hex_bgr(CLUB_COLORS["MCI"]), {"A": "#d2fa4f", "B": "#c75000"})
assert side == "B" and conf >= 0.15, (side, conf)
print("ok")
