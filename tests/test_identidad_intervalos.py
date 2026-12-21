import unittest
from tools.identidad_intervalos import interval,support


class IdentityReview(unittest.TestCase):
    def setUp(self):
        self.ids={1:{i:[10,20,30,40] for i in range(7)},2:{i:[10,20,30,40] for i in range(7,16)}}
        self.crop=dict(frames=list(range(16)),x=5,y=10)
        self.row=dict(type='video_tracks',points=[[15,20]]*16,timestamps=[i/2 for i in range(16)],object_ids=[0]*16)
        self.query=dict(samples=list(range(16)),elements=[self.row])

    def check_support(self):
        return support(self.query,self.crop,self.ids,['cross',1,2,6,7])

    def test_follow(self):
        self.assertEqual(self.check_support(),(True,[7,9]))

    def test_new_identity(self):
        self.row['object_ids'][7:]=[1]*9
        self.assertFalse(self.check_support()[0])

    def test_crossed_to_opponent(self):
        self.row['points'][7:]=[[200,200]]*9
        self.assertFalse(self.check_support()[0])

    def test_no_evidence(self):
        self.query['elements']=[]
        self.assertFalse(self.check_support()[0])

    def test_no_propagation_through_absence(self):
        self.assertEqual(interval([0,2,4,50,52],2),(0,4))
        self.assertEqual(interval([0,2,4,50,52],52),(50,52))

    def test_duplicates(self):
        self.row['timestamps']=[0]*7+[4]*9
        self.assertFalse(self.check_support()[0])
