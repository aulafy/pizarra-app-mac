"""RF-DETR en Core ML: cajas en su sitio, umbral, vídeos más bajos que la tesela y vuelta a PyTorch si no carga."""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402

from analytics import pipeline as P  # noqa: E402


class Falso:
    """Ve una persona donde hay un cuadrado blanco (y otra dudosa), con las salidas en el formato del modelo."""
    def __init__(self):
        self.formas = []

    def predict(self, d):
        x = d["x"]; self.formas.append((x.shape, x.dtype)); t = P.RFDETR_TILE
        b, l = np.zeros((1, 300, 4), np.float16), np.full((1, 300, 2), -9, np.float16)
        ys, xs = np.nonzero(x[0, 0] > 2)                   # blanco ya normalizado
        if len(xs):
            x1, x2, y1, y2 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
            b[0, 0] = np.array([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1]) / t; l[0, 0, 0] = 3
            b[0, 1] = [.1, .1, .05, .05]; l[0, 1, 0] = -2   # 12 %: por debajo del umbral
        return {"logits": l, "cajas": b}


def con(modelo, h, w, caja):
    antes = P._RF_ML; P._RF_ML = modelo
    im = np.zeros((h, w, 3), np.uint8); x1, y1, x2, y2 = caja; im[y1:y2, x1:x2] = 255
    try:
        return P.detect_rfdetr(im, 0.3)
    finally:
        P._RF_ML = antes


def test_la_caja_vuelve_a_su_sitio_y_no_se_repite():
    for h, w, caja in ((1080, 1920, (1700, 900, 1740, 1000)), (1080, 1920, (640, 400, 690, 520)), (468, 854, (300, 200, 340, 300)), (704, 704, (10, 10, 60, 130))):
        m = Falso(); r = con(m, h, w, caja)
        assert len(r) == 1, (caja, r)
        assert np.abs(r[0, :4] - caja).max() < 2.5 and r[0, 4] > 0.9, (caja, r)
        assert set(m.formas) == {((1, 3, 704, 704), np.dtype("float16"))}


class Desborda(Falso):
    """Como el modelo de verdad: la caja de quien toca el borde se sale unos píxeles de la imagen."""
    def predict(self, d):
        o = super().predict(d); c = o["cajas"][0, 0]
        if c[2]:
            c[2] += 8 / 704; c[3] += 8 / 704
        return o


def test_las_cajas_no_se_salen_de_la_imagen_ni_dan_recortes_vacios():
    # 16-12-2026: un jugador en el borde de arriba daba y1 = -1, el recorte salía vacío y el análisis se caía al 39 %
    for caja in ((300, 0, 340, 90), (0, 200, 30, 300), (824, 380, 854, 468)):
        r = con(Desborda(), 468, 854, caja)
        assert len(r) == 1 and (r[0, :2] >= 0).all() and r[0, 2] <= 854 and r[0, 3] <= 468, r
    im = np.zeros((468, 854, 3), np.uint8)
    raras = [[68, -1.03, 189, 260], [-5, -5, -1, -1], [900, 500, 950, 600], [10, 10, 10, 10], [50, 60, 40, 30]]
    assert all(c.size for c in P.crops_of(im, np.array(raras)))
    assert P.crops_of(im, np.array([[10, 20, 30, 60]]))[0].shape == (40, 20, 3)


def test_sin_nadie():
    assert con(Falso(), 1080, 1920, (0, 0, 0, 0)).shape == (0, 5)


def test_si_no_se_puede_usar_se_sigue_con_pytorch():
    antes = P._RF_ML, P.RFDETR_COREML
    try:
        with tempfile.TemporaryDirectory() as t:
            malo = Path(t) / "x.mlpackage"; malo.mkdir()
            for f in (malo, Path(t) / "no.mlpackage"):
                P._RF_ML, P.RFDETR_COREML = None, f
                assert P._rf_coreml() is None and P._rf_coreml() is None
    finally:
        P._RF_ML, P.RFDETR_COREML = antes


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
    print("RF-DETR Core ML: OK")
