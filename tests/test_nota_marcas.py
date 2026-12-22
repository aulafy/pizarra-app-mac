"""La nota de un campo marcado a mano: sube de «dudosa» a «buena» solo si coinciden todas las pruebas."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analytics.calib_check import con_marcas  # noqa: E402

CHK = dict(score=.438, advantage=.379, label="dudosa")
CAL = dict(method="marcas", anchors=2, marks_px=2.4, confirmed=1.0, coverage=1.0, background_px=.48)
BIEN = dict(checked=100, implausible_share=0.0)


class Nota(unittest.TestCase):
    def test_todo_coincide(self):
        r = con_marcas(CHK, CAL, BIEN)
        self.assertEqual((r["label"], r["label_lines"]), ("buena", "dudosa"))

    def test_una_mala_sigue_mala(self):
        self.assertEqual(con_marcas(dict(CHK, label="mala", advantage=.1), CAL)["label"], "mala")

    def test_cualquier_duda_la_deja_dudosa(self):
        for c, k in ((dict(method="auto"), {}), (dict(anchors=1), {}), (dict(marks_px=9), {}), (dict(marks_px=None), {}), (dict(background_px=float("nan")), {}), (dict(background_px=3), {}),
                     (dict(coverage=.6), {}), (dict(confirmed=.5), {}), ({}, dict(advantage=.2))):
            self.assertEqual(con_marcas(dict(CHK, **k), dict(CAL, **c), BIEN)["label"], "dudosa", (c, k))
        self.assertEqual(con_marcas(CHK, CAL, dict(BIEN, implausible_share=.2))["label"], "dudosa")
        self.assertEqual(con_marcas(CHK, CAL, {})["label"], "dudosa")     # sin comprobar los jugadores
        self.assertEqual(con_marcas(CHK, dict(CAL, marks_px=0), BIEN)["label"], "buena")
        self.assertEqual(con_marcas(CHK, None)["label"], "dudosa")


if __name__ == "__main__":
    unittest.main()
