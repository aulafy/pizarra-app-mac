"""Quien mira el partido desde la banda no cuenta como jugador; quien juega pegado a ella, sí."""
import sys
import unittest
from unittest import mock
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analytics.metrics import GOALKEEPER, PLAYER, REFEREE, assign_roles_and_teams, parados_en_banda  # noqa: E402

FPS, L, W = 30.0, 105.0, 68.0


def track(tid, x, y, seg=10.0, cls=PLAYER):
    f = np.arange(0, int(seg * FPS), 2)
    s = np.linspace(0, 1, len(f))
    return pd.DataFrame(dict(frame=f, track_id=tid, cls=cls, team_vote=1.0, x=x(s) if callable(x) else x, y=y(s) if callable(y) else y))


class Banda(unittest.TestCase):
    D = pd.concat([
        track(1, 40.0, 0.3), track(2, 60.0, 67.5),                      # mirando, en cada banda
        track(3, lambda s: 20 + 40 * s, 0.5),                           # extremo que corre por la línea
        track(4, 50.0, lambda s: 0.5 + 12 * s),                         # saca de banda y entra
        track(5, 50.0, 0.5, seg=3.0),                                   # poco tiempo: no se sabe
        track(6, 50.0, 30.0),                                           # parado en el centro
        track(7, 1.0, 0.5),                                             # espera para sacar un córner
        track(8, 50.0, 0.5, cls=GOALKEEPER),
    ], ignore_index=True)

    def test_quien_sobra(self):
        self.assertEqual(parados_en_banda(self.D, FPS, L, W), {1, 2, 8})
        self.assertEqual(parados_en_banda(self.D.iloc[:0], FPS, L, W), set())

    def test_se_mueve(self):
        """Dos carreras cortas unidas con un hueco largo, un ir y venir de 3 m y un saque de banda lento: juegan."""
        a, b = track(1, lambda s: 40 + 3 * s, 0.5, seg=2.5), track(1, lambda s: 50 + 3 * s, 0.5, seg=2.5)
        vaiven = track(2, lambda s: 60 + 1.5 * np.sin(2 * np.pi * 5 * s), 0.5, seg=20.0)
        saque = track(3, lambda s: 30 + 1.7 * s, 0.5, seg=5.0)
        d = pd.concat([a, b.assign(frame=b["frame"] + 3000), vaiven, saque], ignore_index=True)
        self.assertEqual(parados_en_banda(d, FPS, L, W), set())

    def test_arbitro_corregido(self):
        """Un suplente que parecía árbitro y pasa a jugador por la camiseta tampoco cuenta."""
        d = pd.concat([track(1, 40.0, 0.3, cls=REFEREE), track(2, 50.0, 30.0)], ignore_index=True)
        with mock.patch("analytics.arbitros.check_referees", lambda roles, *a, **k: ({1: PLAYER}, {})):
            self.assertEqual(list(assign_roles_and_teams(d, length=L, width=W, fps=FPS, colors={1: [0, 0, 0]}).index), [2])

    def test_roles(self):
        """Solo se quita a los jugadores; sin saber los fotogramas por segundo no se toca nada."""
        self.assertEqual(sorted(assign_roles_and_teams(self.D, length=L, width=W, fps=FPS).index), [3, 4, 5, 6, 7, 8])
        self.assertEqual(len(assign_roles_and_teams(self.D, length=L, width=W)), 8)

    def test_sin_posicion(self):
        self.assertEqual(parados_en_banda(self.D.assign(x=np.nan, y=np.nan), FPS, L, W), set())


if __name__ == "__main__":
    unittest.main()
