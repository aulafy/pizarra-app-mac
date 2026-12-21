"""analytics/reentrada.py: une la vuelta clara y se abstiene cuando dos compañeros encajan igual."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analytics import reentrada as R  # noqa: E402


def _tramo(tid, f0, f1, x0, x1, y=100.0):
    n = f1 - f0 + 1
    return [dict(frame=f0 + i, track_id=tid, x1=x0 + (x1 - x0) * i / max(n - 1, 1) - 5, x2=x0 + (x1 - x0) * i / max(n - 1, 1) + 5,
                 y1=y - 18, y2=y) for i in range(n)]


def test_une_vuelta_clara():
    d = pd.DataFrame(_tramo(1, 0, 50, 100, 110) + _tramo(2, 300, 350, 118, 125) + _tramo(3, 0, 350, 600, 600, y=300))
    m = R.unir_banco(d)
    assert m[1] == m[2] and m[3] != m[1]


def test_se_abstiene_si_hay_dos_iguales():
    d = pd.DataFrame(_tramo(1, 0, 50, 100, 100) + _tramo(4, 0, 50, 100, 100, y=104) + _tramo(2, 300, 350, 100, 100, y=102))
    m = R.unir_banco(d)
    assert m[2] == 2
