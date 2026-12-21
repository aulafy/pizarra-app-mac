import unittest
import numpy as np
import cv2
from analytics.midline import foreground_stripe, compare_midline


class MidlineTest(unittest.TestCase):
    def setUp(self):
        self.img = np.full((540,960,3), (55,95,80), dtype=np.uint8)

    def test_occluded(self):
        cv2.line(self.img, (300,200), (330,500), (98,127,116), 5)
        self.img[290:340,290:340] = (5,10,165)
        stripe = foreground_stripe(self.img)
        np.testing.assert_allclose(stripe[:,0], [302,330], atol=2)

    def test_no_paint(self):
        self.assertIsNone(foreground_stripe(self.img))
        self.img[215:280,300:310] = 255
        self.assertIsNone(foreground_stripe(self.img))

    def test_conflicting(self):
        self.img[:,300:305] = 180
        self.img[:,600:605] = 180
        self.assertIsNone(foreground_stripe(self.img))

    def test_projection(self):
        stripe = np.array([[525,220],[525,500]])
        H = np.diag([.1,.1,1])
        self.assertTrue(compare_midline(stripe,H,105,960)['aligned'])
        H[0,1] = .01
        self.assertFalse(compare_midline(stripe,H,105,960)['aligned'])
        self.assertIsNone(compare_midline(None,H,105,960))
        self.assertIsNone(compare_midline(stripe,np.zeros((3,3)),105,960))
