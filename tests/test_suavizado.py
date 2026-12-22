"""El temblor de una cámara baja no puede convertirse en metros corridos."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analytics import suavizado  # noqa: E402

FPS = 30


def recorrido(s):
    return np.linalg.norm(np.diff(s, axis=0), axis=1).sum()


class Suavizado(unittest.TestCase):
    def setUp(self):
        t = np.arange(0, 20, 1 / FPS)
        self.T = np.c_[30 + 3 * t, 30 + 4 * np.sin(t / 2)]
        rg = np.random.default_rng(3)
        self.O = self.T + np.c_[rg.normal(0, .03, len(t)), rg.normal(0, .5, len(t))]      # diez veces más hacia el fondo
        self.O[1::2] = np.nan
        self.C = np.tile([.03 ** 2 + .0025, .25, 0.], (len(t), 1))

    def test_distancia(self):
        s = suavizado.suaviza(self.O, self.C, FPS)
        self.assertTrue(np.isfinite(s).all())
        self.assertLess(abs(recorrido(s) / recorrido(self.T) - 1), .03)
        self.assertLess(np.median(np.linalg.norm(s - self.T, axis=1)), .25)

    def test_punto_disparatado(self):
        self.O[300:314, 1] += 6                                 # medio segundo tapado
        s = suavizado.suaviza(self.O, self.C, FPS)
        self.assertLess(np.abs(s - self.T)[290:325].max(), 1.5)

    def test_pocas_observaciones(self):
        O = np.full((10, 2), np.nan)
        O[2] = 1, 1
        self.assertIs(suavizado.suaviza(O, self.C[:10], FPS), O)

    def test_un_pixel_vale_mas_hacia_el_fondo(self):
        f, h = 2235., 3.6                                       # cámara horizontal a 3,6 m, imagen → suelo
        H = np.linalg.inv(np.array([[f, 960, 0], [0, 540, f * h], [0, 1, 0]]))
        v = 540 + f * h / np.array([15., 50.])
        c = suavizado.covarianza(H, np.array([960., 960.]), v)
        self.assertGreater(c[1, 1], 30 * c[1, 0])
        self.assertGreater(c[1, 1], 10 * c[0, 1])


if __name__ == "__main__":
    unittest.main()
