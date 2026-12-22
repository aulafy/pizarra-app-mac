"""Una llegada al área por ataque: ni un rebote ni un segundo de balón sin dueño la cuentan dos veces."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analytics import phases  # noqa: E402

FPS, N = 25, 25 * 40


def llegadas(balon, dueño):
    """balon: [(segundo, x)] que se interpola; dueño: [(desde, hasta, equipo)] en segundos."""
    f = np.arange(N)
    b = pd.DataFrame(dict(frame=f, x=np.interp(f / FPS, *zip(*balon)), y=34.))
    pos = pd.DataFrame([dict(frame=i, team=k) for a, z, k in dueño for i in range(int(a * FPS), int(z * FPS))])
    t = pd.concat(pd.DataFrame(dict(frame=f, x=x, y=34., team_label=k, label=f"{k}{i}", role=r, estimated=False))
                  for k, xs in (("A", (3, 30, 40, 50)), ("B", (102, 80, 70, 60))) for i, (x, r) in enumerate(zip(xs, ("goalkeeper",) + ("player",) * 3)))
    r = phases.detect(t, b, pos, FPS, N)
    r = r if isinstance(r, list) else r["phases"]
    return [p for p in r if p["type"] == "llegada_area" and p["team"] == "A"]


class Llegadas(unittest.TestCase):
    def test_rebote_es_la_misma(self):
        q = llegadas([(0, 80), (5, 95), (6, 95), (8, 82), (10, 97), (40, 97)], [(0, 6, "A"), (8.5, 12, "A")])
        self.assertEqual(len(q), 1)
        self.assertGreater(q[0]["value"], 96)

    def test_si_la_tuvo_el_rival_son_dos(self):
        self.assertEqual(len(llegadas([(0, 80), (5, 95), (6, 95), (8, 82), (10, 97), (40, 97)], [(0, 6, "A"), (6.5, 8, "B"), (8.5, 12, "A")])), 2)

    def test_si_vuelve_atras_son_dos(self):
        self.assertEqual(len(llegadas([(0, 80), (5, 95), (6, 95), (8, 50), (10, 97), (40, 97)], [(0, 6, "A"), (9, 12, "A")])), 2)

    def test_mucho_despues_son_dos(self):
        self.assertEqual(len(llegadas([(0, 80), (5, 95), (6, 95), (8, 82), (18, 97), (40, 97)], [(0, 6, "A"), (17, 20, "A")])), 2)


if __name__ == "__main__":
    unittest.main()
