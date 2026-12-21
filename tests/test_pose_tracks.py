import unittest
import numpy as np
from analytics.pose_tracks import associate, project, reconcile, observation
from tools.pose_review import evaluate


def player(x,team):
    return dict(p=np.array([float(x),100.]),h=90.,score=.9,vote=team,feature=np.zeros(6))


class PoseTest(unittest.TestCase):
    def test_crossing(self):
        rows={f:[player(10*f,'A'),player(40-10*f,'B')] for f in range(5)}
        rows[3].reverse()
        paths=associate(rows,set(),10)
        self.assertEqual(len(paths),2)
        for t in paths:
            self.assertEqual(len(set(o['vote'] for _,o in t)),1)

    def test_cut_forbids_reconnection(self):
        rows={f:[player(2,'A')] for f in range(8)}
        paths=reconcile(associate(rows,{4},30),{4},30)
        self.assertEqual(len(paths),2)

    def test_ambiguous_gap(self):
        paths=[[(f,player(1,'A')) for f in times] for times in ((0,1),(3,4),(3,4))]
        self.assertEqual(len(reconcile(paths,set(),30)),3)

    def test_returns_to_camera_coordinates(self):
        path=[(f,player(10,'A')) for f in (2,4,6)]
        offsets={f:np.array([3*f,0]) for f in range(9)}
        frames=project([path],offsets)
        self.assertEqual(sorted(frames),list(range(2,7)))
        self.assertEqual(frames[3][0]['x'],19)
        self.assertFalse(frames[3][0]['observed'])

    def test_rejects_missing_ankles(self):
        k=np.ones((17,3))
        k[15:,2]=0
        self.assertIsNone(observation(np.zeros((300,300,3)),dict(box=[10,20,50,100,.9],
                         pose=k),np.zeros(2),True))

    def test_no_double_count(self):
        result,_=evaluate({3:[dict(x=20,y=20,team='A')]},{'3':{'A':[[9,10],[10,10]]}},1920,1080)
        self.assertEqual(result['found'],1)
        self.assertEqual(result['correct'],1)
