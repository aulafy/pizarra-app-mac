"""Filtro por posición de cámara (analytics/camera_pose.py): una cámara que gira y hace zoom no cambia de sitio; una
calibración que la pone en otro sitio (o dentro del campo) está mal."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analytics.camera_pose import camera_center, main_position, plausible, position_gate  # noqa: E402
from analytics.profile import from_meta  # noqa: E402
from analytics.trajcal import camera_H  # noqa: E402

IW, IH, FPS = 1920, 1080, 30.0
PITCH = from_meta({"profile": {"format": "f11"}})


def _H(C, yaw, pit, f=1400.0):
    """Homografía imagen → campo de una cámara en C (mirando desde y < 0 hacia el campo)."""
    Hf2i = camera_H((*C, yaw, pit, 0.0, np.log(f)), IW, IH)
    Hi = np.linalg.inv(Hf2i)
    return Hi / Hi[2, 2]


def test_camera_center_recovers_position():
    C = (52.5, -8.0, 6.0)
    c = camera_center(_H(C, 0.2, 0.25), IW, IH, PITCH.width)
    assert c is not None and np.linalg.norm(c - np.array(C)) < 0.5


def test_plausible():
    assert plausible(np.array([52.5, -8.0, 6.0]), PITCH)
    assert not plausible(np.array([40.0, 30.0, 8.0]), PITCH)      # dentro del campo
    assert not plausible(np.array([52.5, -8.0, 90.0]), PITCH)     # demasiado alta
    assert plausible(np.array([52.5, 2.0, 4.0]), PITCH)           # casi en la banda (error de estimación)


def test_position_gate_fixed_camera():
    rng = np.random.default_rng(0)
    C = (52.5, -8.0, 6.0)
    Hs, wrong = {}, set()
    for k, f in enumerate(range(0, 3000, 2)):
        t = f / FPS
        if 40 <= t < 60:                                          # 20 s de calibraciones malas (cámara en otro sitio)
            Cw = (rng.uniform(20, 85), rng.uniform(10, 60), rng.uniform(3, 12))
            Hs[f] = _H(Cw, rng.uniform(-0.5, 0.5), 0.3); wrong.add(f)
        else:
            Hs[f] = _H((C[0] + rng.normal(0, 1), C[1] + rng.normal(0, 1), C[2]), 0.6 * np.sin(t / 10), 0.25,
                       1200 + 300 * np.cos(t / 7))
    valid, info = position_gate(Hs, IW, IH, PITCH, FPS)
    assert info["fixed"]
    assert np.linalg.norm(np.array(info["position"]) - np.array(C)) < 2.0
    assert not (valid & wrong)                                    # ninguna mala pasa
    good = set(Hs) - wrong
    assert len(valid & good) / len(good) > 0.97                   # y casi todas las buenas sí


def test_main_position_ignores_bad_majority_inside_pitch():
    # la mitad de las calibraciones ponen la cámara en mitad del campo: la mediana caería ahí; el grupo plausible, no
    rng = np.random.default_rng(1)
    Cs = [np.array([52.5, -8.0, 6.0]) + rng.normal(0, 1, 3) for _ in range(40)]
    Cs += [np.array([50.0, 34.0, 8.0]) + rng.normal(0, 1, 3) for _ in range(50)]
    mp = main_position(Cs, PITCH)
    assert mp is not None and np.linalg.norm(mp["C"] - np.array([52.5, -8.0, 6.0])) < 2.0
