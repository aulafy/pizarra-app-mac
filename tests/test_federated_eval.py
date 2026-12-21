"""S-18 · Evaluación de modelos: error en metros de los puntos marcados y resumen por fotogramas."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import federated_eval as F  # noqa: E402


def test_error_de_puntos_y_lineas():
    pts, lines = F.landmarks()
    H = np.diag([0.1, 0.1, 1.0])                                   # 10 píxeles = 1 m
    marks = [dict(id="c_tl", x=10, y=0), dict(id="c_tl#2", x=0, y=30)]
    assert np.allclose(F.point_errors(H, marks, pts, lines), [1.0, 3.0])
    lid, (axis, val) = next(iter(lines.items()))
    m = dict(id=lid, x=val * 10 + 20, y=val * 10 + 20)
    assert np.isclose(F.point_errors(H, [m], pts, lines)[0], 2.0)


def test_resumen_cuenta_fotogramas_sin_calibracion():
    r = F.summarize([0.5, 1.5, 4.0], frames=4, fails=1)
    assert r["median_error_m"] == 1.5 and r["under_1m"] == 0.25 and r["under_2m"] == 0.5 and r["under_5m"] == 0.75
    assert F.summarize([], 3, 3)["median_error_m"] is None


def test_los_puntos_vistos_no_pisan_los_del_campo():
    # antes, «pts» pasaba a ser los puntos detectados y los córners se dejaban de contar sin avisar
    src = (Path(F.__file__)).read_text()
    assert "pts = kp.xy" not in src and "pts = refine" not in src
