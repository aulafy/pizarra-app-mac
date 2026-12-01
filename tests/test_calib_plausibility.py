"""Calibraciones que encajan con las líneas pero ponen a todos en una esquina (issue #4)."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analytics.calib_gate import plausibility
from analytics.profile import from_meta


def _dets(proj, n_frames=60, fps=30):
    rows = []
    rng = np.random.default_rng(0)
    for f in range(n_frames):
        for i in range(10):
            fx, fy = 200 + 150 * i + rng.normal(0, 3), 700 + 20 * (i % 3)
            x, y = proj(fx, fy)
            rows.append(dict(frame=f, track_id=i, foot_x_px=fx, foot_y_px=fy, x=x, y=y, y1=fy - 90, y2=fy))
    return pd.DataFrame(rows)


PITCH = from_meta({})


class Plausibility(unittest.TestCase):
    def _run(self, proj):
        d = _dets(proj)
        Hs = {f: np.eye(3) for f in range(60)}
        return plausibility(d, Hs, PITCH, 30, 1920)

    def test_buena(self):
        bad, info = self._run(lambda fx, fy: (fx / 1920 * 50 + 20, 30 + (fy - 700) / 10))
        self.assertEqual(bad, set()); self.assertEqual(info["implausible"], 0)

    def test_aplastada_en_una_esquina(self):
        bad, info = self._run(lambda fx, fy: (1 + fx / 1920 * 1.5, 1 + (fy - 700) / 100))
        self.assertEqual(len(bad), 60); self.assertGreater(info["aplastada"], 0)

    def test_fuera_del_campo(self):
        bad, info = self._run(lambda fx, fy: (fx / 1920 * 50 + 20, -20.0))
        self.assertEqual(len(bad), 60); self.assertGreater(info["fuera"], 0)

    def test_pocos_jugadores_no_se_juzga(self):
        d = _dets(lambda fx, fy: (1.0, 1.0))
        d = d[d.track_id < 3]
        bad, info = plausibility(d, {f: np.eye(3) for f in range(60)}, PITCH, 30, 1920)
        self.assertEqual(bad, set()); self.assertEqual(info["checked"], 0)


if __name__ == "__main__":
    unittest.main()
