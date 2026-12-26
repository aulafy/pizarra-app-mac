"""Una posición de cámara y dos imágenes marcadas: el resto del vídeo tiene que salir solo, y sin líneas, hueco."""
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analytics import marcas
from analytics.calib_check import _markings
from analytics.profile import from_meta, landmarks
from analytics.trajcal import camera_H

P = from_meta({})
W, H, FPS, N = 1280, 720, 10, 240
C = np.array([50.0, -14.0, 9.0])


def camara(f):
    return np.r_[C, 0.55 * np.sin(f / 60), 0.24, 0.0, np.log(1000)]


def proyecta(c, xy):
    q = np.c_[xy[:, 0], P.width - xy[:, 1], np.ones(len(xy))] @ camera_H(c, W, H).T
    return np.where(q[:, 2:] > 1e-9, q[:, :2] / np.where(np.abs(q[:, 2:]) < 1e-9, 1e-9, q[:, 2:]), np.nan)


def _fondo():
    """Puntos fijos del mundo, muy lejos o en el césped: lo que reconoce analytics/panorama.py."""
    r = np.random.default_rng(3)
    t = r.uniform(-1.6, 1.6, 900)
    lejos = np.c_[C[0] + 400 * np.sin(t), C[1] + 400 * np.cos(t), r.uniform(2, 70, 900)]
    return lejos, r.uniform(2, 9, (900, 2)), r.integers(0, 255, (900, 3))


FONDO = _fondo()


def imagen(f, lineas=True, fondo=False):
    img = np.zeros((H, W, 3), np.uint8)
    img[:] = (50, 130, 60)
    if fondo:
        from analytics.panorama import rotacion
        c = camara(f)
        q = (FONDO[0] - C) @ rotacion(c[3:]).T
        for (x, y, z), t, col in zip(q, *FONDO[1:]):
            if z > 1:
                u, v = x / z * np.exp(c[6]) + W / 2, y / z * np.exp(c[6]) + H / 2
                if -20 < u < W + 20 and -20 < v < H:
                    cv2.rectangle(img, (int(u - t[0]), int(v - t[1])), (int(u + t[0]), int(v + t[1])), tuple(int(k) for k in col), -1)
    for m in _markings(P, 0.25) if lineas else []:
        q = proyecta(camara(f), m)
        for a, b in zip(q[:-1], q[1:]):
            if np.isfinite([a, b]).all() and np.abs([a, b]).max() < 5000:
                cv2.line(img, tuple(int(v) for v in np.round(a)), tuple(int(v) for v in np.round(b)), (235, 235, 235), 3)
    return img


def clics(f, rng):
    pts = [(p["x"], p["y"]) for p in landmarks(P)["points"]]
    q = proyecta(camara(f), np.array(pts, float))
    return [(u + rng.normal(0, 2), v + rng.normal(0, 2), x, y) for (u, v), (x, y) in zip(q, pts) if 5 < u < W - 5 and 5 < v < H - 5][:7]


def flujo(deriva=0.0):
    """Movimiento medido, con un desvío constante como el real."""
    M = np.tile(np.eye(3), (N, 1, 1))
    for f in range(1, N):
        M[f] = camera_H(camara(f) + [0, 0, 0, deriva, 0, 0, 0], W, H) @ np.linalg.inv(camera_H(camara(f - 1), W, H))
    return marcas.Flujo(np.arange(N), M, np.ones(N, bool), W)


class Marcas(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.video = Path(cls.tmp.name) / "v.mp4"
        out = cv2.VideoWriter(str(cls.video), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
        for f in range(N):
            out.write(imagen(f, lineas=f < 180))             # los últimos 6 s, sin una sola línea
        out.release()
        rng = np.random.default_rng(0)
        cls.marcadas = {30: clics(30, rng), 120: clics(120, rng)}
        cls.r = marcas.calibrar(cls.video, cls.marcadas, {}, flujo(0.0004), P, W, H, FPS, N, log=lambda *_: None)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_situa_la_camara(self):
        rms, cam = marcas.posicion(self.marcadas, W, H, P.length, P.width)
        self.assertLess(rms, 4)
        self.assertLess(np.linalg.norm(next(iter(cam.values()))[:3] - C), 1.5)

    def test_aparta_un_clic_equivocado(self):
        mal = {f: list(p) for f, p in self.marcadas.items()}
        u, v, x, y = mal[30][2]
        mal[30][2] = (u + 80, v - 10, x, y)
        fuera = []
        _, cam = marcas.posicion(mal, W, H, P.length, P.width, fuera)
        self.assertEqual([(f, c[:2]) for f, c, _ in fuera], [(30, (u + 80, v - 10))])
        self.assertLess(np.linalg.norm(cam[30][:3] - C), 1.5)
        limpio = []
        marcas.posicion(self.marcadas, W, H, P.length, P.width, limpio)
        self.assertEqual(limpio, [])

    def test_error_en_metros(self):
        Hs, info = self.r
        self.assertEqual(info["method"], "marcas")
        err = []
        for f in range(0, 165):
            self.assertIn(f, Hs)
            xy = np.array([[x, y] for x in np.arange(5, 105, 10) for y in np.arange(5, 68, 10)], float)
            q = proyecta(camara(f), xy)
            v = np.isfinite(q).all(1) & (q[:, 0] > 0) & (q[:, 0] < W) & (q[:, 1] > 0) & (q[:, 1] < H)
            p = cv2.perspectiveTransform(q[v].reshape(-1, 1, 2), Hs[f]).reshape(-1, 2)
            err.append(np.median(np.linalg.norm(p - xy[v], axis=1)))
        self.assertLess(np.percentile(err, 95), 0.6)

    def test_sin_lineas_hay_hueco(self):
        Hs, _ = self.r
        self.assertNotIn(239, Hs)

    def test_pocas_marcas(self):
        self.assertIsNone(marcas.calibrar(self.video, {30: self.marcadas[30][:2]}, {}, flujo(), P, W, H, FPS, N, log=lambda *_: None))


class Referencias(unittest.TestCase):
    def test_partido_entero(self):
        """Con 48 imágenes en 96 minutos no se reconocían entre sí (la luz cambia) y el campo salía torcido."""
        from analytics.marcas import _n_referencias
        self.assertEqual([_n_referencias(60 * m) for m in (1, 10, 30)], [48, 48, 48])
        self.assertGreaterEqual(_n_referencias(60 * 96), 150)
        self.assertLessEqual(_n_referencias(60 * 300), 160)          # las parejas crecen con el cuadrado

    def test_muchas_lineas(self):
        """Más de 32.767 puntos de una vez hacían fallar OpenCV y se perdía la calibración."""
        from analytics.plano import MAX_IMAGENES, _consulta, _repartidas
        D = np.arange(20, dtype=np.float32).reshape(4, 5)
        q = np.tile([[1., 2.], [3., 1.]], (20000, 1))
        np.testing.assert_allclose(_consulta(D, q), np.tile([11., 8.], 20000))
        self.assertEqual(len(_consulta(D, np.zeros((0, 2)))), 0)
        self.assertEqual(_repartidas(list(range(50)), {3}), list(range(50)))
        r = _repartidas(list(range(160)), {5, 77})
        self.assertEqual(len(r), MAX_IMAGENES); self.assertTrue({5, 77, 0, 159} <= set(r))


class ConFondo(unittest.TestCase):
    """Con fondo reconocible: todo el vídeo, aunque falten líneas, y las medidas del campo si no son las de serie."""

    def test_todo_el_video_y_las_medidas(self):
        from dataclasses import replace
        with tempfile.TemporaryDirectory() as d:
            video = Path(d) / "v.mp4"
            out = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
            for f in range(N):
                out.write(imagen(f, lineas=f < 180, fondo=True))
            out.release()
            # el entrenador no sabe que el campo mide 105 x 68: parte de unas medidas equivocadas
            otro = replace(P, length=101.0, width=65.0)
            de = {(p["id"]): (p["x"], p["y"]) for p in landmarks(otro)["points"]}
            ids = {(round(p["x"], 3), round(p["y"], 3)): p["id"] for p in landmarks(P)["points"]}
            rng = np.random.default_rng(1)
            clic = {f: [(u, v, *de[ids[round(x, 3), round(y, 3)]]) for u, v, x, y in clics(f, rng)] for f in (30, 120)}
            Hs, info = marcas.calibrar(video, clic, {}, flujo(0.0004), otro, W, H, FPS, N, log=lambda *_: None, plano_png=Path(d) / "plano.png")
            self.assertTrue((Path(d) / "plano.png").exists())
        self.assertEqual(info.get("track"), "panorama")
        self.assertGreater(info["coverage"], 0.98)
        self.assertLess(abs(info["pitch"]["length"] - P.length), 1.0)
        self.assertLess(abs(info["pitch"]["width"] - P.width), 1.0)
        err = []
        for f in (0, 60, 130, 200, 235):
            xy = np.array([[x, y] for x in np.arange(5, 105, 10) for y in np.arange(5, 68, 10)], float)
            q = proyecta(camara(f), xy)
            v = np.isfinite(q).all(1) & (q[:, 0] > 0) & (q[:, 0] < W) & (q[:, 1] > 0) & (q[:, 1] < H)
            p = cv2.perspectiveTransform(q[v].reshape(-1, 1, 2), Hs[f]).reshape(-1, 2)
            err.append(np.median(np.linalg.norm(p - xy[v], axis=1)))
        self.assertLess(max(err), 0.8)

    def test_lente_curva(self):
        from analytics.panorama import curva, endereza
        p = np.random.default_rng(0).uniform([0, 0], [W, H], (200, 2))
        self.assertLess(np.abs(curva(endereza(p, W, H, .25, 7.0), W, H, .25, 7.0) - p).max(), 0.05)

    def test_lente_entre_fotogramas_clave(self):
        """El movimiento se mide en el vídeo curvo y las homografías van sobre píxeles rectos: hay que pasar de uno a otro."""
        from analytics.panorama import curva
        lente, k = dict(k1=.27, f=2235.0), marcas.ANCHO / W
        lf = np.log(lente["f"])

        def c(f):
            return np.r_[C, -.5 + .008 * f, .12, 0, lf]
        g = np.stack(np.meshgrid(np.linspace(.05, .95, 9) * W, np.linspace(.3, .95, 7) * H), -1).reshape(-1, 2)
        Hr = {f: marcas.a_homografia(np.r_[c(f)[:6], lf + np.log(k)], marcas.Campo(P), W, H) for f in range(25)}
        M = np.tile(np.eye(3), (25, 1, 1))
        for f in range(1, 25):
            X = cv2.perspectiveTransform(g.reshape(-1, 1, 2), Hr[f - 1])
            b = curva(cv2.perspectiveTransform(X, np.linalg.inv(Hr[f])).reshape(-1, 2), W, H, .27, lf)
            M[f] = cv2.findHomography(curva(g, W, H, .27, lf), b, 0)[0]
        fl = marcas.Flujo(np.arange(25), M, np.ones(25, bool), W)
        err = {}
        for nombre, le in (("con", lente), ("sin", None)):
            Hs = marcas._todos_los_fotogramas({0: Hr[0], 24: Hr[24]}, {0, 24}, fl, 25, W, H, lente=le)
            q = np.float64([[[.2 * W, .5 * H]], [[.5 * W, .7 * H]], [[.8 * W, .5 * H]]])
            err[nombre] = np.linalg.norm(cv2.perspectiveTransform(q, Hs[12]) - cv2.perspectiveTransform(q, Hr[12]), axis=2).max()
        self.assertLess(err["con"], .5)
        self.assertLess(err["con"], err["sin"])


if __name__ == "__main__":
    unittest.main()
