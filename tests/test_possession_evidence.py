import unittest

import pandas as pd

from analytics.metrics import possession, _merge_contested


class Evidence(unittest.TestCase):
    def run_clip(self, x, detected, other=10, team="A", valid=None):
        frames = range(len(x))
        ball = pd.DataFrame(dict(frame=frames, x=x, y=0., detected=detected))
        tracks = pd.DataFrame([
            dict(frame=f, x=pos, y=0., team_label=t, label=label, role="player", estimated=False)
            for f in frames for pos,t,label in [(0,"A","A01"),(other,team,team+"02")]])
        return possession(tracks, ball, 10, valid)

    def test_interpolation_alone_cannot_start_control(self):
        p,e = self.run_clip([0]*8+[10]*8, [False]*16)
        self.assertTrue(p.team.isna().all())
        self.assertTrue(e.empty)

    def test_expiry_even_when_interpolation_tracks_the_player(self):
        p,_ = self.run_clip([0]*25, [True]*3+[False]*22)
        self.assertEqual(p.possessor[9],"A01")
        self.assertTrue(p.team.iloc[10:].isna().all())

    def test_duel_is_not_control(self):
        p,e = self.run_clip([.5,.4,.6]*5, True, 1, "B")
        self.assertTrue(p.team.isna().all())
        self.assertTrue(e.empty)

    def test_real_contacts_allow_short_pass_across_unseen_flight(self):
        x = [0]*4+[None]*4+[10]*4
        p,e = self.run_clip(x, [True]*4+[False]*4+[True]*4)
        self.assertEqual(e.type.tolist(),["pass"])
        self.assertEqual(e.release_s.tolist(),[.3])
        self.assertEqual(p.possessor.iloc[-1],"A02")

    def test_distant_teleport_is_not_a_turnover(self):
        _,e = self.run_clip([0]*4+[30]*4, True, 30, "B")
        self.assertTrue(e.empty)

    def test_no_merge_across_invalid_frame(self):
        events = [dict(frame=f,type="turnover",from_label=a,to_label=b)
                  for f,a,b in [(2,"A1","B1"),(8,"B1","A2")]]
        self.assertEqual(_merge_contested(events,{"A1":"A","A2":"A"},10,set(range(10))-{5}),events)

    def test_intermediate_jump_is_review_only(self):
        frames = range(12)
        ball = pd.DataFrame(dict(frame=frames, x=[0]*4+[4,40,6,8]+[10]*4, y=0., detected=True))
        tracks = pd.DataFrame([
            dict(frame=f, x=x, y=0., team_label="A", label=str(x), role="player", estimated=False)
            for f in frames for x in (0,10)])
        review = []
        _, events = possession(tracks, ball, 10, review=review)
        self.assertTrue(events.empty)
        self.assertEqual([e["reason"] for e in review], ["salto"])
        ball.loc[5,"x"] = 5
        ball.loc[3:10,"detected"] = False
        review = []
        _, events = possession(tracks, ball, 10, review=review)
        self.assertTrue(events.empty)
        self.assertEqual([e["reason"] for e in review], ["sin_balon"])
