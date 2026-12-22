"""El balón de repuesto y el punto de penalti no son el balón; el balón parado que sale rodando, sí."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analytics.balon_quieto import elige, fondo, quietos, sobran  # noqa: E402

FPS, W, N = 25, 1920, 500
PASO = 3.0                                                # la cámara gira: el fondo se mueve 3 px por fotograma


def flujo(n=N, corte=None):
    M = np.tile(np.eye(3), (n, 1, 1)); M[1:, 0, 2] = -PASO
    ok = np.ones(n, bool)
    if corte is not None:
        ok[corte] = False
    return dict(frames=np.arange(n), M=M, ok=ok)


def b(filas):
    return pd.DataFrame(filas, columns=["frame", "x_px", "y_px", "conf"])


rng = np.random.default_rng(0)
repuesto = lambda fs: [(f, 1800 - PASO * f + rng.normal(0, 1), 300 + rng.normal(0, 1), .8) for f in fs]  # noqa: E731
juego = lambda fs: [(f, 400 + 8 * f % 1200, 600 + 40 * np.sin(f / 9), .4) for f in fs]  # noqa: E731


class Quieto(unittest.TestCase):
    def test_repuesto_fuera_y_gana_el_que_se_mueve(self):
        r, solo = elige(b(repuesto(range(0, 200, 2)) + juego(range(0, 100, 2))), flujo(), FPS, W)
        self.assertEqual((len(r), solo), (50, 50))
        self.assertTrue((r["conf"] == .4).all())

    def test_visto_a_ratos(self):
        self.assertTrue(quietos(b(repuesto(range(0, 400, 40))), flujo(), FPS, W).all())

    def test_el_que_rueda_despacio_se_queda(self):
        lento = [(f, 900 - PASO * f + 1.2 * f, 500, .7) for f in range(0, 200, 2)]
        self.assertFalse(quietos(b(lento), flujo(), FPS, W).any())

    def test_saque_guarda_el_ultimo_segundo(self):
        parado = [(f, 900 - PASO * f, 500, .7) for f in range(0, 150, 2)]
        sale = [(f, 900 - PASO * f + 12 * (f - 148), 500, .7) for f in range(150, 190, 2)]
        q = quietos(b(parado + sale), flujo(), FPS, W); f = np.array([x[0] for x in parado + sale])
        self.assertTrue(q[f < 120].all())
        self.assertFalse(q[f >= 125].any())

    def test_sin_movimiento_medido_no_se_toca(self):
        self.assertFalse(quietos(b(repuesto(range(0, 200, 2))), None, FPS, W).any())
        self.assertIsNone(fondo({}))

    def test_lo_ya_elegido_no_se_vuelve_a_juzgar(self):
        d = b(repuesto(range(0, 200, 2))).assign(src=["det", "roi"] * 50)
        self.assertEqual(sobran(d, flujo(), FPS, W, elegido=True).tolist(), [False, True] * 50)
        self.assertTrue(sobran(d, flujo(), FPS, W).all())
        self.assertFalse(sobran(d.drop(columns="src"), flujo(), FPS, W, elegido=True).any())

    def test_camara_fija(self):
        d = b([(f, 700, 300, .8) for f in range(0, 200, 2)])
        self.assertTrue(quietos(d, fondo(dict(fixed_camera={"k": 1})), FPS, W).all())

    def saque(self, paso, cam=0.0, n=150, v=12):
        """Balón parado `n` fotogramas que sale a `v` px por fotograma sobre el fondo; al salir, la cámara lo sigue a `cam`."""
        fr = np.arange(0, N, paso)
        ido = np.maximum(0, fr - n + 1)                    # fotogramas desde que arranca
        M = np.tile(np.eye(3), (len(fr), 1, 1)); M[1:, 0, 2] = -cam * np.diff(ido)
        f = fr[fr < n + 40]
        q = quietos(b([(k, 900 + max(0, k - n + 1) * (v - cam), 500, .7) for k in f]),
                    dict(frames=fr, M=M, ok=np.ones(len(fr), bool)), FPS, W)
        self.assertTrue(q[f < n - 30].all())
        self.assertFalse(q[f >= n - 20].any())

    def test_la_camara_sigue_al_balon(self):
        self.saque(2, cam=12.0)

    def test_se_lo_llevan_sin_que_se_vea(self):
        """Parado y visto siempre; de golpe falta y su sitio sigue en la imagen: se guarda el último segundo."""
        d = b([(f, 900, 500, .7) for f in range(0, 150, 2)]); q = quietos(d, fondo(dict(fixed_camera={"k": 1})), FPS, W)
        self.assertTrue(q.all())                           # sin saber qué fotogramas se analizaron después, no se decide
        fijo = dict(frames=np.arange(0, 300, 2), M=np.tile(np.eye(3), (150, 1, 1)), ok=np.ones(150, bool))
        q = quietos(d, fijo, FPS, W); f = d["frame"].to_numpy()
        self.assertTrue(q[f < 120].all())
        self.assertFalse(q[f >= 125].any())

    def test_uno_de_cada_cuatro(self):
        self.saque(4)

    def test_un_corte_no_es_un_arranque(self):
        antes = [(f, 1800 - PASO * f, 300, .8) for f in range(0, 100, 2)]
        d = b(antes + [(f, 1500 + 12 * (f - 98), 300, .8) for f in range(100, 130, 2)])
        q = quietos(d, flujo(corte=100), FPS, W)
        self.assertTrue(q[:50].all())
        self.assertFalse(q[50:].any())

    def test_camara_fija_con_dos_videos(self):
        d = b([(f, 700, 300, .8) for f in range(0, 76, 2)])
        self.assertFalse(quietos(d, fondo(dict(fixed_camera={"k": 1}, camera_cuts=[38])), FPS, W).any())

    def test_corte_de_plano(self):
        d = b([(f, 1800 - PASO * f, 300, .8) for f in range(0, 80, 2)])
        self.assertFalse(quietos(d, flujo(corte=40), FPS, W).any())   # dos ratos de 1,6 s: no llega


if __name__ == "__main__":
    unittest.main()
