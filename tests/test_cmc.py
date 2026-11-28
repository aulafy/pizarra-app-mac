"""Compensación del movimiento de cámara en el seguimiento (analytics/cmc.py)."""
import sys
from pathlib import Path

import numpy as np
import supervision as sv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analytics.cmc import _jacobian, compensate  # noqa: E402


def _det(x, y, w=20, h=45):
    return sv.Detections(xyxy=np.array([[x, y, x + w, y + h]], float), confidence=np.array([0.9]),
                         class_id=np.array([2]))


def _run(with_cmc: bool) -> tuple[set, int]:
    """(ids, fotogramas del barrido en que el jugador sale del seguimiento)."""
    tr = sv.ByteTrack(frame_rate=15, minimum_consecutive_frames=3)
    ids, seen = set(), 0
    x = 500.0
    for k in range(12):
        if k >= 6:                                   # la cámara barre 40 px por fotograma: el jugador «se mueve»
            M = np.array([[1, 0, -40.0], [0, 1, 0], [0, 0, 1]])
            x -= 40
            if with_cmc:
                compensate(tr, M)
        out = tr.update_with_detections(_det(x, 300))
        ids |= set(out.tracker_id.tolist())
        seen += int(k >= 6 and len(out) > 0)
    return ids, seen


def test_pan_keeps_the_same_track():
    ids, seen = _run(False)
    assert seen == 0                                  # sin compensar, durante el barrido el jugador desaparece
    ids, seen = _run(True)
    assert ids == {1} and seen == 6                   # compensando, el mismo track en todo el barrido


def test_jacobian_of_zoom():
    M = np.diag([1.5, 1.5, 1.0])
    p, J = _jacobian(M, 10.0, 20.0)
    assert np.allclose(p, [15, 30]) and np.allclose(J, np.diag([1.5, 1.5]))
