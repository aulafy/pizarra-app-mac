"""Puntuar la calibración en varios hilos da lo mismo que de uno en uno, y el esqueleto rápido es el de siempre."""
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analytics.calib_check import recorre  # noqa: E402
from analytics.fixedcal import _thin  # noqa: E402


def thin_de_antes(mask):
    m = (mask > 0).astype(np.uint8); skel = np.zeros_like(m)
    el = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    while m.any():
        er = cv2.erode(m, el)
        skel |= m & ~cv2.dilate(er, el) & 1
        m = er
    return skel


class Recorre(unittest.TestCase):
    def test_esqueleto(self):
        rng = np.random.default_rng(3)
        for _ in range(6):
            m = np.zeros((240, 320), np.uint8)
            for _ in range(12):
                a, b = rng.integers(0, 320, 2), rng.integers(0, 240, 2)
                cv2.line(m, (int(a[0]), int(b[0])), (int(a[1]), int(b[1])), 1, int(rng.integers(1, 14)))
            m |= (rng.random(m.shape) < .02).astype(np.uint8)
            np.testing.assert_array_equal(_thin(m), thin_de_antes(m))
        self.assertEqual(int(_thin(np.zeros((20, 20), np.uint8)).sum()), 0)

    def test_video(self):
        """Cada imagen con su fotograma, aunque unas tarden más que otras; pasado el final del vídeo no hay nada."""
        with tempfile.TemporaryDirectory() as d:
            f = str(Path(d) / "v.avi"); w = cv2.VideoWriter(f, cv2.VideoWriter_fourcc(*"MJPG"), 25, (64, 48))
            for k in range(60):
                w.write(np.full((48, 64, 3), 4 * k, np.uint8))
            w.release()
            hilos = set()

            def puntua(img, k):
                hilos.add(threading.get_ident()); time.sleep(.02 if k % 3 else .06)
                return round(float(img.mean()) / 4)
            keys = list(range(0, 70, 3)); r = recorre(Path(f), keys, puntua, hilos=4)
            self.assertEqual(list(r), [k for k in keys if k < 60])
            for k, v in r.items():
                self.assertLessEqual(abs(v - k), 1)
            self.assertGreater(len(hilos), 1)

    def test_error(self):
        """Si puntuar falla, se sabe: no queda a medias en silencio."""
        with tempfile.TemporaryDirectory() as d:
            f = str(Path(d) / "v.avi"); w = cv2.VideoWriter(f, cv2.VideoWriter_fourcc(*"MJPG"), 25, (64, 48)); w.write(np.zeros((48, 64, 3), np.uint8)); w.release()
            with self.assertRaises(ZeroDivisionError):
                recorre(Path(f), [0], lambda img, k: 1 / 0)


if __name__ == "__main__":
    unittest.main()
