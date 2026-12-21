import unittest
from tools.banco_amateur import evaluar


class Banco(unittest.TestCase):
    def setUp(self):
        self.samples = [dict(id=str(i), width=640, height=480, grupo="prueba",
                             historico=None, coreml=[30, 40]) for i in range(4)]
        self.labels = [dict(id="0", estado="visible", x=15, y=40),
                       dict(id="1", estado="visible", x=14, y=40),
                       dict(id="2", estado="ausente"), dict(id="3", estado="dudoso")]

    def test_umbral_y_ausencias(self):
        old, new = evaluar(self.samples, self.labels, 15)
        self.assertIsNone(old["precision"])
        self.assertEqual(old["omitidos"], 2)
        self.assertEqual(new["aciertos"], 1)
        self.assertEqual(new["falsos"], 2)
        self.assertEqual(new["sensibilidad"], .5)

    def test_marcas_invalidas(self):
        for row in [self.labels[0], dict(id="5"), dict(id="1", estado="visible", x=640,y=10)]:
            with self.assertRaises(ValueError):
                list(evaluar(self.samples, [self.labels[0], row], 15))


class Rescate(unittest.TestCase):
    def test_continuidad_a_ambos_lados(self):
        from tools.rescate_balon import compatible
        p = [40,50,.8]
        self.assertTrue(compatible(p,[[35,50,.3]],[[45,50,.5]]))
        self.assertFalse(compatible(p,[p],[p]))
        self.assertFalse(compatible(p,[],[p]))
        self.assertFalse(compatible(p,[[15,40,.8]],[[45,48,.9]]))

    def test_medicion_con_rescate(self):
        row = dict(id="1", width=640, height=480, grupo="prueba", historico=None,
                   coreml=None, rescate=[30,40])
        results = list(evaluar([row],[dict(id="1",estado="visible",x=30,y=40)],15))
        self.assertEqual([r["aciertos"] for r in results],[0,0,1])
