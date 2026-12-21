import unittest
import numpy as np
from analytics.kit_review import evidence, kit_segments


class KitReview(unittest.TestCase):
    def test_white_yellow_and_background(self):
        image=np.full((100,40,3),255,np.uint8)
        self.assertEqual(evidence(image),"white")
        image[:50]=(20,220,240)
        image[50:]=(220,70,30)
        self.assertEqual(evidence(image),"yellow")
        image[:]=(50,140,80)
        self.assertIsNone(evidence(image))
        self.assertIsNone(evidence(image[:15]))

    def test_unknown_gaps_and_role_changes(self):
        spans=kit_segments({(2,7):"white",(1,7):"white",(4,7):"yellow",(5,7):"ref"},"B")
        self.assertEqual(spans[7],[[1,2,"B"],[4,4,"A"],[5,5,"R"]])
