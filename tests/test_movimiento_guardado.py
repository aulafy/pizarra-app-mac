"""Al marcar el campo se aprovecha el movimiento de cámara que ya midió el análisis: mismo recorrido, cortes en su sitio."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analytics.camera import movimiento_guardado  # noqa: E402


class Guardado(unittest.TestCase):
    def _npz(self, d, fs, M, ok):
        f = Path(d) / "camera_flow.npz"; np.savez_compressed(f, frames=np.array(fs), M=np.array(M), ok=np.array(ok), stride=2)
        return f

    def test_producto_y_corte(self):
        rng = np.random.default_rng(1); fs = list(range(0, 41, 2)); M = []
        for _ in fs:
            m = np.eye(3); m[:2, 2] = rng.normal(0, 12, 2); m[0, 0] += rng.normal(0, .01); m[2, 0] = rng.normal(0, 1e-6); M.append(m)
        ok = [False] + [True] * 20; ok[10] = False
        with tempfile.TemporaryDirectory() as d:
            M2, ok2 = movimiento_guardado(self._npz(d, fs, M, ok), 42)
        self.assertEqual(list(np.flatnonzero(~ok2)), [0, 20])       # un corte se cuenta una vez
        for k in range(1, 21):
            if k != 10:
                P = M2[2 * k] @ M2[2 * k - 1]
                np.testing.assert_allclose(P / P[2, 2], M[k] / M[k][2, 2], atol=1e-9)
        self.assertGreater(np.abs(M2[1] - np.eye(3)).max(), 0)       # el intermedio también se mueve
        np.testing.assert_array_equal(M2[41], np.eye(3))

    def test_no_vale(self):
        """Medida a medias (otro vídeo, análisis cortado) o sin archivo: se mide de nuevo."""
        with tempfile.TemporaryDirectory() as d:
            self.assertIsNone(movimiento_guardado(Path(d) / "no.npz", 100))
            f = self._npz(d, range(0, 40, 2), [np.eye(3)] * 20, [True] * 20)
            self.assertIsNone(movimiento_guardado(f, 100))
            self.assertIsNotNone(movimiento_guardado(f, 40))


if __name__ == "__main__":
    unittest.main()
