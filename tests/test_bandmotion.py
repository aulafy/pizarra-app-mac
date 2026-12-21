import unittest
import cv2
import numpy as np
from analytics.bandmotion import motion,interpolate
from analytics.bandcal import solve,constrain_band


class MotionTest(unittest.TestCase):
    def test_roundtrip(self):
        step = np.eye(3)
        step[0,2] = 3
        last = np.eye(3)
        last[0,2] = -9
        out = interpolate(np.eye(3),last*-2,[step]*3)
        self.assertAlmostEqual(out[1][0,2],-3)
        self.assertAlmostEqual(out[2][0,2],-6)
        self.assertEqual(interpolate(np.eye(3),last,[step,None,step]),{})
        self.assertEqual(interpolate(np.eye(3),last,[step]*10),{})

    def test_flat_and_translated(self):
        img = np.zeros((540,960),np.uint8)
        self.assertIsNone(motion(img,img))
        img = np.random.default_rng(42).integers(0,255,img.shape,dtype=np.uint8)
        H = motion(img,np.roll(img,4,axis=1))
        self.assertIsNotNone(H)
        xy = cv2.perspectiveTransform(np.float32([[[310,255]]]),H)
        np.testing.assert_allclose(xy[0,0],[314,255],atol=.2)

    def test_parallel_band(self):
        t = np.linspace(0,2*np.pi,320)
        pts = np.column_stack((200*np.cos(t),200+60*np.sin(t)))
        stripe,band = (0,480),(0,404)
        e = constrain_band((4,201,200,60,.01),pts,stripe,band)
        self.assertIsNotNone(e)
        H = solve(e,stripe,band,105,68,10,near=True,distributed=True)
        for x in [0,150,720,950]:
            q = H @ [x,404,1]
            self.assertAlmostEqual(q[1]/q[2],68,places=7)

    def test_smoothing_uses_camera_motion(self):
        from analytics.bandmotion import transported_median,jitter
        shift = np.eye(3)
        shift[0,2] = 5
        motion_steps = {i:shift for i in range(10)}
        exact = {i:np.linalg.matrix_power(shift,-i) for i in range(11)}
        noisy = {i:h.copy() for i,h in exact.items()}
        noisy[5][0,2] += 2
        recovered = transported_median(noisy,motion_steps)
        self.assertAlmostEqual(recovered[5][0,2],-25,places=4)
        self.assertLess(jitter(recovered,motion_steps)['quantiles'][1],1e-4)
        del noisy[4]
        self.assertNotIn(4,transported_median(noisy,motion_steps))


class BridgeTest(unittest.TestCase):
    def setUp(self):
        self.raw = {i:np.diag([.1,.1,1.]) for i in [0,1,77,78]}
        self.flow = {i:np.eye(3) for i in range(78)}
        self.stripes = {i:np.array([[525,205],[525,500]]) for i in range(2,77)}

    def fill(self,cuts=()):
        from analytics.bandmotion import bridge_gaps
        return bridge_gaps(self.raw,self.flow,self.stripes,30,105,cuts)[0]

    def test_long_gap(self):
        self.assertEqual(set(self.fill()),set(range(2,77)))
        self.assertFalse(self.fill([40]))
        self.assertFalse(self.fill([1]))
        del self.raw[0]
        self.assertFalse(self.fill())

    def test_missing_stripe_or_motion(self):
        self.stripes[31] = self.stripes[31]+[20,0]
        self.assertFalse(self.fill())
        for i in range(25,55):
            del self.stripes[i]
        self.assertFalse(self.fill())
        self.flow[40] = None
        self.assertFalse(self.fill())

    def test_divergent_anchors(self):
        self.raw[0][0,2] += 5
        self.assertFalse(self.fill())

    def test_unrelated_images(self):
        rng = np.random.default_rng(42)
        a,b = rng.integers(0,255,(2,540,960),dtype=np.uint8)
        self.assertIsNone(motion(a,b))


class ConsensusTest(unittest.TestCase):
    def test_outlier_and_cut(self):
        from analytics.bandmotion import anchor_consensus
        anchors = {i:np.eye(3) for i in [1,2,4,5,7,9]}
        anchors[4][0,2] = 100
        flow = {i:np.eye(3) for i in range(10)}
        self.assertEqual(set(anchor_consensus(anchors,flow)),{1,2,5,7,9})
        del flow[3]
        self.assertEqual(set(anchor_consensus(anchors,flow)),{5,7,9})


class RobustTest(unittest.TestCase):
    def test_isolated_outlier_and_scale(self):
        from analytics.bandmotion import robust_series
        raw = {i:np.eye(3)*(-1 if i%2 else 1) for i in range(21)}
        raw[10][0,2] = 50
        result = robust_series(raw,{i:np.eye(3) for i in range(20)},30)
        self.assertLess(abs(result[10][0,2]),.01)
        self.assertEqual(raw[10][0,2],50)

    def test_no_blending_across_cut(self):
        from analytics.bandmotion import robust_series
        raw = {i:np.eye(3) for i in range(10)}
        for i in range(5,10):
            raw[i][0,2] = .05
        flow = {i:np.eye(3) for i in range(9) if i!=4}
        result = robust_series(raw,flow,30)
        self.assertAlmostEqual(result[4][0,2],0)
        self.assertAlmostEqual(result[5][0,2],.05)
        with self.assertRaises(ValueError):
            robust_series(raw,flow,0)
