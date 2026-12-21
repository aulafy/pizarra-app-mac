import unittest
import pandas as pd
from analytics.ball_jumps import mask_jumps


class BallJumps(unittest.TestCase):
    def setUp(self):
        self.b = pd.DataFrame(dict(frame=range(13),detected=[i%2==0 for i in range(13)],
                                    x=10.,y=15.,x_px=250.,y_px=300.))
        self.b.loc[4:8,["x","x_px"]] = [31.,680.]

    def test_return(self):
        self.assertEqual(mask_jumps(self.b,30),set(range(3,10)))
        self.assertTrue(self.b.loc[3:9,"x"].isna().all())
        self.assertEqual(self.b.detected.sum(),4)

    def test_cut(self):
        self.assertFalse(mask_jumps(self.b,30,set(range(13))-{5}))

    def test_no_return(self):
        self.b.loc[10:,["x","x_px"]] = [31.,680.]
        self.assertFalse(mask_jumps(self.b,30))

    def test_calibration_only(self):
        self.b["x_px"]=250.
        self.assertFalse(mask_jumps(self.b,30))
