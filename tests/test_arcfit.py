import unittest
import cv2
import numpy as np
from analytics.arcfit import fit_arc
from analytics.midline import align_midline
from tools.evaluar_arcos import circle, distances


class ArcTest(unittest.TestCase):
    def setUp(self):
        self.H = np.array([[.05,0,29.],[0,.3,-38.],[0,0,1.]])
        self.stripe = np.array([[480.,220],[480.,500]])
        self.image = np.full((540,960,3),(50,100,75),np.uint8)

    def test_alignment(self):
        H = align_midline(self.stripe,self.H,105,(960,540))
        self.assertAlmostEqual((H @ [480,250,1])[0],52.5)
        self.assertIsNone(align_midline(self.stripe+300,self.H,105,(960,540)))
        self.assertIsNone(align_midline(None,self.H,105,(960,540)))
        self.assertIsNone(align_midline(self.stripe,np.zeros((3,3)),105,(960,540)))

    def test_blank(self):
        self.assertIsNone(fit_arc(self.image,self.stripe,self.H,105,68,9.15))

    def test_recover_arc(self):
        cv2.ellipse(self.image,(480,210),(200,25),0,0,360,(160,180,167),2)
        H = fit_arc(self.image,self.stripe,self.H,105,68,9.15)
        self.assertIsNotNone(H)
        points = np.array([[280,210],[680,210],[480,185],[480,235]])
        err = distances(points,circle(H,105,68,9.15))
        self.assertLess(np.median(err),5)
