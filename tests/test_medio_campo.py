import unittest
from tools.revisar_medio_campo import projected_x


class TestMedioCampo(unittest.TestCase):
    def test_scale_and_offset(self):
        self.assertAlmostEqual(projected_x([[.1, 0, 2.5], [0,1,0], [0,0,1]], 840), 500)

    def test_projective(self):
        self.assertAlmostEqual(projected_x([[1,0,0],[0,1,0],[0,.001,1]], 1000), 105)

    def test_horizontal(self):
        self.assertIsNone(projected_x([[0,1,0],[1,0,0],[0,0,1]], 100))
