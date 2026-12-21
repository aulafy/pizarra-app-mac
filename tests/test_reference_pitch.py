import unittest
import numpy as np
from analytics.reference_pitch import extract,register,select


class ReferenceTest(unittest.TestCase):
    def setUp(self):
        self.H = np.diag([.1,.1,1.])
        self.stripe = np.array([[525,200],[525,490]])

    def test_require_paint_and_consensus(self):
        anchors = {0:self.H,1:-self.H}
        self.assertIsNotNone(select(anchors,self.stripe,105))
        self.assertIsNone(select(anchors,None,105))
        self.assertIsNone(select(anchors,self.stripe+30,105))
        self.assertIsNone(select({0:self.H},self.stripe,105))

    def test_reject_conflicting_groups(self):
        other = self.H.copy()
        other[1,2] += 5
        anchors = {0:self.H,1:self.H,2:other,3:other}
        self.assertIsNone(select(anchors,self.stripe,105))
        del anchors[3]
        _,_,votes = select(anchors,self.stripe,105)
        self.assertEqual(set(votes),{0,1})

    def test_registration_direction_and_mask(self):
        rng = np.random.default_rng(42)
        image = rng.integers(0,255,(540,960),dtype=np.uint8)
        feature = extract(image,[[100,100,250,450]])
        self.assertFalse(np.any(((feature.xy>=[100,100])&(feature.xy<=[250,450])).all(axis=1)))
        dst = extract(np.roll(image,17,axis=1),[])
        H = register(feature,dst)
        self.assertIsNotNone(H)
        q = H @ [250.,250.,1.]
        np.testing.assert_allclose(q[:2]/q[2],[267,250],atol=.2)
        self.assertIsNone(register(feature,extract(rng.integers(0,255,image.shape,dtype=np.uint8),[])))

    def test_missing_features(self):
        self.assertIsNone(extract(np.zeros((540,960),dtype=np.uint8),[]))
        self.assertIsNone(register(None,None))
