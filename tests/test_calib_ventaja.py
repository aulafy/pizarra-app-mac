"""La etiqueta de calibración: ni una calibración a medias ni una puesta al azar pueden salir «buena»."""
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analytics.calib_check import GOOD_ADV, _markings, _projector, advantage
from analytics.profile import from_meta

P = from_meta({})
# cámara de grada: esquinas del campo → píxeles
H = cv2.getPerspectiveTransform(np.float32([[420, 260], [1500, 260], [2300, 1000], [-380, 1000]]),
                                np.float32([[0, 0], [105, 0], [105, 68], [0, 68]])).astype(float)


def campo(textura=0):
    img = np.zeros((1080, 1920, 3), np.uint8); img[:] = (50, 130, 60)
    proj = _projector(H, P)
    for m in _markings(P):
        q = proj(m)
        cv2.polylines(img, [np.round(q).astype(np.int32)], False, (235, 235, 235), 4)
    if textura:
        rng = np.random.default_rng(0)
        for x, y in rng.integers([0, 200], [1920, 1080], (textura, 2)):
            cv2.line(img, (int(x), int(y)), (int(x) + 14, int(y) + 3), (190, 205, 195), 3)
    return img


def movida(dx, dy, sx=1.0, sy=1.0):
    return np.array([[sx, 0, dx], [0, sy, dy], [0, 0, 1.0]]) @ H


class Ventaja(unittest.TestCase):
    def test_exacta(self):
        self.assertGreater(advantage(campo(), _projector(H, P), P), 0.8)

    def test_solo_encajan_banda_y_medio_campo(self):
        # escala mal alrededor de la línea de medio campo y la banda lejana: esas dos siguen cayendo en su sitio
        A = np.array([[0.8, 0, 52.5 * 0.2], [0, 0.8, 0], [0, 0, 1.0]]) @ H
        self.assertLess(advantage(campo(), _projector(A, P), P), GOOD_ADV)

    def test_cesped_con_textura(self):
        img = campo(6000)
        self.assertLess(advantage(img, _projector(movida(9, 7), P), P), GOOD_ADV)

    def test_circulo_y_medialunas_cuentan(self):
        self.assertEqual(len(_markings(P)), 5 + 7 * 2 + 1)


if __name__ == "__main__":
    unittest.main()
