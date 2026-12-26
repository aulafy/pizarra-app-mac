"""Regresiones: una calibración rechazada no debe producir datos interpolados."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import cv2
import pandas as pd
from analytics import calib_gate, calib_check, metrics
from analytics.profile import DEFAULT
from sim_fixedcal import make_camera


BAD = list(range(15, 22))       # > SHORT_INVALID_S (0,5 s a 10 fps): los huecos más cortos no cortan la posesión


class Capture:
    def __init__(self, *_): self.frame = -1
    def grab(self): self.frame += 1; return True
    def retrieve(self): return True, self.frame
    def release(self): pass


class CalibrationGaps(unittest.TestCase):
    def test_sparse_homographies_sampled_by_time_and_no_long_bridging(self):
        hs = {i: np.eye(3) for i in [0, 5, 10, 100, 105]}
        seen = []
        def score(img, *_):
            seen.append(img)
            return .9
        with patch.object(calib_check.cv2, 'VideoCapture', Capture), patch.object(calib_gate, 'score_frame', score):
            valid, _ = calib_gate.gate(Path('unused'), hs, None, 10, step_s=1)
        self.assertEqual(seen, [0, 10, 100, 105])
        self.assertEqual(valid, {0, 5, 10, 100, 105})

    def test_bad_neighbor_blocks_uncertain_calibration(self):
        hs = {i: np.eye(3) for i in range(31)}
        scores = {0: .9, 10: None, 20: .0, 30: .9}
        with patch.object(calib_check.cv2, 'VideoCapture', Capture), patch.object(calib_gate, 'score_frame', lambda image, *_: scores[image]):
            valid, _ = calib_gate.gate(Path('unused'), hs, None, 10, step_s=1)
        self.assertEqual(valid, {0, 30})

    def test_unreadable_video_has_no_valid_frames(self):
        class Broken(Capture):
            def grab(self): return False
        with patch.object(calib_check.cv2, 'VideoCapture', Broken):
            valid, info = calib_gate.gate(Path('unused'), {0: np.eye(3)}, None, 10)
        self.assertEqual(valid, set())
        self.assertEqual(info['checked'], 0)

    def test_uno_de_cada_dos_fotogramas(self):
        """El modo de fábrica analiza 1 de cada 2: tiene que dar velocidad, tiempo y posesión como si los viera todos."""
        fps, f = 30, np.arange(0, 301)
        full = pd.DataFrame(dict(frame=f, x=20 + 4 * f / fps, y=30.0, x_px=10.0, y_px=10.0))     # 4 m/s = 14,4 km/h
        half = full[full.frame % 2 == 0]
        a, b = metrics.smooth_track(full, fps), metrics.smooth_track(half, fps, 2)
        self.assertEqual(int(b.estimated.sum()), 0)
        self.assertEqual(a.speed_kmh.notna().sum(), b.speed_kmh.notna().sum())
        self.assertAlmostEqual(float(b.speed_kmh.median()), 14.4, places=1)
        hueco = metrics.smooth_track(half[(half.frame < 100) | (half.frame > 106)], fps, 2)      # hueco de verdad: 99 a 107
        self.assertEqual(sorted(hueco.loc[hueco.estimated, "frame"]), list(range(99, 108)))
        for seg, st in ((full, 1), (half, 2)):
            tr = metrics.smooth_track(seg, fps, st).assign(label="A1", role="player", team_label="A")
            pos, _ = metrics.possession(tr, metrics.ball_track(seg, 301, set(range(301))), fps, set(range(301)))
            self.assertGreater(pos.team.notna().mean(), .9)

    def test_whole_gap_limits(self):
        for fps in (25, 30):
            for gap in (5, 6, 12, 13, 6 * fps, 6 * fps + 1, 8 * fps):
                with self.subTest(fps=fps, gap=gap):
                    raw = pd.DataFrame(dict(frame=[0, gap+1], x=[1., 2.], y=[1., 1.],
                                            x_px=[10., 20.], y_px=[10., 10.]))
                    player = metrics.smooth_track(raw, fps)
                    self.assertEqual(len(player) - player.estimated.sum(), 2)
                    self.assertEqual(player.estimated.sum(), gap if gap <= 6 * fps else 0)
                    for valid in (None, set(range(gap+2))):
                        ball = metrics.ball_track(raw, gap+2, valid)
                        self.assertEqual(ball.detected.sum(), 2)
                        for col in ("x", "y", "x_px", "y_px"):
                            self.assertEqual(ball[col].count(), gap+2 if gap <= 12 else 2)

    def test_short_gap_excluded_from_physical_stats(self):
        raw = pd.DataFrame(dict(frame=np.arange(100), x=np.arange(100)/25, y=1.))
        track = metrics.smooth_track(raw.drop(index=range(45, 50)), 25)
        self.assertTrue(track.loc[track.frame.between(45, 50), "speed_kmh"].isna().all())
        self.assertEqual(metrics.player_physical(track, 25)["seconds_tracked"], 3.8)

    def test_ball_does_not_interpolate_across_bad_calibration(self):
        raw = pd.DataFrame({'frame': [0, 4], 'x': [1., 5.], 'y': [1., 5.], 'x_px': [1., 5.], 'y_px': [1., 5.]})
        b = metrics.ball_track(raw, 5, {0, 1, 3, 4})
        self.assertTrue(b.loc[[1, 2, 3], 'x'].isna().all())

    def test_compute_keeps_rejected_frames_out_of_tracks_and_ball(self):
        n = 40
        dets = pd.DataFrame([dict(frame=f, track_id=1, cls=metrics.PLAYER, team_vote=0,
                                  foot_x_px=10., foot_y_px=10.) for f in range(n)])
        ball = pd.DataFrame([dict(frame=f, x_px=10., y_px=10.) for f in range(n)])
        identity = np.eye(3).reshape(-1)
        homs = pd.DataFrame([dict(frame=f, segment=0, **{f'h{i}': v for i, v in enumerate(identity)})
                             for f in range(n)])
        # homografía identidad: no es una cámara física (el filtro por posición de cámara la quitaría entera)
        meta = dict(fps=10, frames=n, width=100, height=100, video_path='unused', position_gate=False)
        valid = set(range(n)) - set(BAD)
        with patch.object(calib_gate, 'gate', return_value=(valid, {'checked': 1})):
            result = metrics.compute(dets, ball, homs, meta)
        self.assertFalse(result['tracks']['frame'].isin(BAD).any())
        self.assertTrue(result['ball'].loc[BAD, 'x'].isna().all())
        self.assertTrue(result['possession'].loc[BAD, 'possessor'].isna().all())

    def test_fixed_camera_score_uses_distorted_projection(self):
        cam = make_camera(6, 3, 100, -0.08)
        image = np.zeros((1080, 1920, 3), dtype=np.uint8)
        with patch.object(calib_check, '_score_projected', return_value=.7) as scorer:
            self.assertEqual(calib_check.score_fixed_frame(image, cam, DEFAULT), .7)
        points = calib_check._samples(DEFAULT)
        expected = cam.field_to_image(points[cam.in_view(points)])
        np.testing.assert_allclose(scorer.call_args.args[1], expected)
        ideal = cam.field_to_image(points[cam.in_view(points)])
        undistorted = cv2.perspectiveTransform(points[cam.in_view(points)].reshape(-1, 1, 2), cam.H_undist).reshape(-1, 2)
        self.assertGreater(np.max(np.linalg.norm(ideal - undistorted, axis=1)), 5.)

    def test_fixed_camera_rejects_uncalibrated_frames(self):
        cam = make_camera(6, 3, 100, -0.08)
        n = 40
        foot = cam.field_to_image(np.array([[50., 30.]]))[0]
        dets = pd.DataFrame([dict(frame=f, track_id=1, cls=metrics.PLAYER, team_vote=0,
                                  foot_x_px=foot[0], foot_y_px=foot[1]) for f in range(n)])
        ball = pd.DataFrame([dict(frame=f, x_px=foot[0], y_px=foot[1]) for f in range(n)])
        meta = dict(fps=10, frames=n, width=1920, height=1080, video_path='unused', fixed_camera=cam.to_dict())
        valid = set(range(n)) - set(BAD)
        with patch.object(calib_gate, 'gate', return_value=(valid, {'checked': 1})) as gate:
            result = metrics.compute(dets, ball, None, meta)
        self.assertIsNotNone(gate.call_args.kwargs['camera'])
        self.assertFalse(result['tracks']['frame'].isin(BAD).any())
        self.assertTrue(result['ball'].loc[BAD, 'x'].isna().all())
        self.assertTrue(result['possession'].loc[BAD, 'possessor'].isna().all())

    def _possession(self, bad):
        f = np.arange(20)
        tracks = pd.DataFrame({'frame': f, 'role': 'player', 'team_label': 'A', 'estimated': False,
                               'x': 1., 'y': 1., 'label': 'A01'})
        return metrics.possession(tracks, pd.DataFrame({'frame': f, 'x': 1., 'y': 1.}), 10, set(f) - set(bad))

    def test_possession_is_reset_on_bad_calibration(self):
        pos, events = self._possession(range(6, 12))
        self.assertTrue(pos.loc[6:12, 'possessor'].isna().all())
        self.assertEqual(pos.loc[14, 'possessor'], 'A01')
        self.assertTrue(events.empty)

    def test_possession_survives_a_single_bad_frame(self):
        pos, _ = self._possession([6])
        self.assertEqual(pos.loc[7, 'possessor'], 'A01')


if __name__ == '__main__': unittest.main()
