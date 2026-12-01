"""Asignación de equipos por color del torso (issue #3): petos rosas frente a negro, árbitro amarillo."""
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analytics import teamcolor

RNG = np.random.default_rng(0)
ROSA, NEGRO, AMARILLO = (180, 105, 255), (30, 30, 30), (0, 220, 240)    # BGR


def _muestras(bgr, n=9, ruido=12):
    """Torsos sintéticos (camiseta con ruido sobre fondo de césped) pasados por torso_lab, como en el pipeline."""
    out = []
    for _ in range(n):
        img = np.zeros((30, 20, 3), float); img[:] = (40, 140, 60)
        img[:, 3:-3] = np.array(bgr, float) + RNG.normal(0, ruido, (30, 14, 3))
        out.append(teamcolor.torso_lab(np.clip(img, 0, 255).astype(np.uint8)))
    return out


def _partido(n_por_equipo=8, arbitros=1):
    cols, real = {}, {}
    t = 0
    for eq, c in ((0, ROSA), (1, NEGRO)):
        for _ in range(n_por_equipo):
            cols[t], real[t] = _muestras(c), eq; t += 1
    for _ in range(arbitros):
        cols[t], real[t] = _muestras(AMARILLO), -1; t += 1
    return cols, real


class ColorEquipos(unittest.TestCase):
    def test_siglip_todo_en_un_equipo_se_corrige(self):
        cols, real = _partido()
        votos = {t: 0 for t in cols}                     # el fallo del issue: todos en el equipo A
        out, rep = teamcolor.refine(votos, cols)
        self.assertEqual(rep["method"], "color")
        rosas = {out.get(t) for t, r in real.items() if r == 0}
        negros = {out.get(t) for t, r in real.items() if r == 1}
        self.assertEqual(len(rosas), 1); self.assertEqual(len(negros), 1); self.assertNotEqual(rosas, negros)
        arb = [t for t, r in real.items() if r == -1][0]
        self.assertNotIn(arb, out)                       # el árbitro se queda sin equipo

    def test_siglip_bueno_no_se_toca(self):
        cols, real = _partido(arbitros=0)
        votos = {t: r for t, r in real.items()}
        out, rep = teamcolor.refine(votos, cols)
        self.assertEqual(out, votos)

    def test_colores_iguales_avisa_y_no_inventa(self):
        cols = {t: _muestras(NEGRO) for t in range(12)}
        votos = {t: t % 2 for t in cols}
        out, rep = teamcolor.refine(votos, cols)
        self.assertEqual(out, votos)
        self.assertIn("warning", rep)

    def test_pocos_tracks_no_se_toca(self):
        cols = {t: _muestras(ROSA if t % 2 else NEGRO) for t in range(4)}
        out, rep = teamcolor.refine({t: 0 for t in cols}, cols)
        self.assertEqual(rep["method"], "siglip")


class TorsoLab(unittest.TestCase):
    def test_amarillo_palido_no_es_blanco(self):
        def lab(bgr):
            img = np.zeros((30, 20, 3), np.uint8); img[:] = (40, 140, 60); img[:, 3:-3] = bgr
            return teamcolor.torso_lab(img)
        self.assertGreater(lab((150, 230, 240))[2] - lab((235, 240, 240))[2], 15)   # b*: amarillo frente a blanco


if __name__ == "__main__":
    unittest.main()
