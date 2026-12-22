"""Una persona, un recuadro; dos jugadores que se tapan siguen siendo dos."""
import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analytics.dobles import quita_dobles  # noqa: E402


def d(*filas):
    return pd.DataFrame(filas, columns=["frame", "track_id", "x1", "y1", "x2", "y2"])


LARGO = [(f, 1, 100, 100, 130, 180) for f in range(10, 20)]


class Dobles(unittest.TestCase):
    def test_iguales_queda_el_seguimiento_largo(self):
        for orden in (1, -1):
            r, n = quita_dobles(d(*(LARGO + [(10, 2, 101, 101, 130, 180)])[::orden]))
            self.assertEqual((n, set(r["track_id"])), (1, {1}))

    def test_solo_las_piernas(self):
        r, n = quita_dobles(d((10, 1, 100, 100, 130, 180), *[(f, 2, 103, 135, 128, 179) for f in range(10, 20)]))
        self.assertEqual(n, 1)
        self.assertEqual(r[r["frame"] == 10]["track_id"].tolist(), [1])

    def test_cortado_por_abajo(self):
        r, n = quita_dobles(d((10, 1, 100, 100, 140, 235), *[(f, 2, 102, 101, 139, 184) for f in range(10, 20)]))
        self.assertEqual((n, r[r["frame"] == 10]["track_id"].tolist()), (1, [1]))
        # misma cabeza y más estrecho: es otro, más lejos
        self.assertEqual(quita_dobles(d((10, 1, 100, 100, 140, 235), (10, 2, 108, 101, 132, 184)))[1], 0)

    def test_dos_jugadores_que_se_tapan(self):
        for otro in ((10, 2, 112, 98, 142, 178), (10, 2, 103, 85, 128, 160), (10, 2, 100, 60, 130, 120)):
            self.assertEqual(quita_dobles(d(*LARGO, otro))[1], 0, otro)

    def test_otro_fotograma_y_vacio(self):
        self.assertEqual(quita_dobles(d(*LARGO))[1], 0)
        self.assertEqual(quita_dobles(d())[1], 0)


if __name__ == "__main__":
    unittest.main()
