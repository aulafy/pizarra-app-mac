import unittest
import numpy as np
from analytics.arcfit import physical_arc, supported_field
from tools.validar_gemelo_arco import project, errors, metrics


class GeometryTest(unittest.TestCase):
    def setUp(self):
        # Cámara situada 40 m sobre el centro, mirando verticalmente hacia abajo.
        q = np.sqrt(.5)
        self.pose = dict(pos=[0,0,40],quat_threejs=[-q,0,0,q],fov_v=90)
        self.H = np.array([[.1,0,-7.5],[0,.1,-6],[0,0,1.]])

    def test_metric_projection(self):
        points = np.array([[0,0],[20,5],[-10,-20],[0,50]])
        px,visible = project(self.pose,points,1200,800)
        np.testing.assert_array_equal(visible,[True,True,True,False])
        np.testing.assert_allclose(px[:3],[[600,400],[800,450],[500,200]])
        np.testing.assert_allclose(errors(self.H,px,points,[52.5,34]),0,atol=1e-10)
        self.H[0,2] += 3
        self.H[1,2] -= 4
        np.testing.assert_allclose(errors(self.H,px,points,[52.5,34]),5)

    def test_abstain(self):
        self.assertIsNone(metrics([]))
        self.assertIsNone(physical_arc(None,(1200,800),105,68,9.15))
        self.assertFalse(supported_field(np.zeros((800,1200,3),np.uint8),self.H,105,68,9.15))

    def test_inverse_circle_transform(self):
        candidate = physical_arc(self.H,(1200,800),105,68,9.15)
        self.assertIsNotNone(candidate)
        np.testing.assert_allclose(candidate/candidate[2,2],self.H,atol=1e-7)
