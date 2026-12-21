import unittest
import numpy as np
from analytics.bandcal import solve, estimate, near_band, far_band


class Bands(unittest.TestCase):
    def test_exact_perspective(self):
        # Círculo de radio 10 con una perspectiva vertical conocida.
        for perspective in [-.12,0,.12]:
            P = np.array([[12,480*perspective/10,480],
                          [0,6+260*perspective/10,260],[0,perspective/10,1]])
            t = np.linspace(0,2*np.pi,1000,endpoint=False)
            arc = P @ [10*np.cos(t),10*np.sin(t),np.ones_like(t)]
            x,y = arc[:2]/arc[2]
            ellipse = (0.,(y.max()+y.min())/2,np.ptp(x)/2,np.ptp(y)/2,0.)
            points = np.array([[-22,15,1],[9,-14,1],[0,0,1.]]).T
            for near in (False,True):
                band = P @ [0,34 if near else -34,1]
                H = solve(ellipse,(0,480),(0,band[1]/band[2]),105,68,10,near=near)
                restored = H @ P @ points
                np.testing.assert_allclose(restored[:2]/restored[2],points[:2]+[[52.5],[34]],atol=.001)

    def test_visibility(self):
        frame = np.full((540,960,3),(30,100,45),np.uint8)
        self.assertIsNone(near_band(frame))
        self.assertIsNone(far_band(frame))
        self.assertIsNone(estimate(frame,None,105,68,9.15))
        frame[150:152] = 220
        frame[472:476] = 220
        self.assertAlmostEqual(far_band(frame)[1],150,delta=2)
        self.assertAlmostEqual(near_band(frame)[1],474,delta=2)

    def test_invalid_crossing(self):
        self.assertIsNone(solve((0,250,100,40,0),(0,480),(0,250),105,68,9.15))
