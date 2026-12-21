import unittest
from tools.evaluar_rescates import validar, cerca_pie


class Revision(unittest.TestCase):
    def test_revision(self):
        samples = [dict(id="a",historico=None,rescate=[8,9])]
        a = dict(id="a",x="8",y="9",revision="Pendiente")
        self.assertEqual(validar(samples,[a])[0]["revision"],"Pendiente")
        for rows in ([],[a,a],[dict(a,x="nan")],[dict(a,y="90")],[dict(a,revision="error")]):
            with self.assertRaises(ValueError):
                validar(samples,rows)

    def test_pie(self):
        boxes = [(10,20,30,100)]
        self.assertTrue(cerca_pie(20,99,boxes))
        self.assertFalse(cerca_pie(20,50,boxes))
        self.assertFalse(cerca_pie(40,99,boxes))
