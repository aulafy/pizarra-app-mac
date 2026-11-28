"""La toma de muestras de equipos debe manejar vídeos sin jugadores detectados."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analytics import metrics, pipeline


class FakeCapture:
    def __init__(self, *_): pass
    def get(self, *_): return 30
    def release(self): pass


class TeamSampling(unittest.TestCase):
    def test_no_crops_does_not_create_classifier(self):
        frames = [np.zeros((60, 60, 3), np.uint8)]
        with patch.object(pipeline.cv2, 'VideoCapture', FakeCapture), \
             patch.object(pipeline.sv, 'get_video_frames_generator', return_value=iter(frames)), \
             patch.object(pipeline, 'detect', return_value=pipeline.sv.Detections.empty()) as detect, \
             patch.object(pipeline, 'TeamClassifier') as classifier:
            result = pipeline.fit_team_classifier(Path('unused'), object(), pipeline.Settings(), {})
        self.assertIsNone(result)
        detect.assert_called_once()
        classifier.assert_not_called()

    def test_enough_crops_trains_classifier(self):
        frames = [np.zeros((60, 60, 3), np.uint8)]
        detections = pipeline.sv.Detections(xyxy=np.array([[1, 1, 10, 10]] * 5, np.float32),
                                           confidence=np.ones(5, np.float32),
                                           class_id=np.full(5, pipeline.PLAYER, np.int32))
        with patch.object(pipeline.cv2, 'VideoCapture', FakeCapture), \
             patch.object(pipeline.sv, 'get_video_frames_generator', return_value=iter(frames)), \
             patch.object(pipeline, 'detect', return_value=detections), \
             patch.object(pipeline, 'TeamClassifier') as classifier:
            result = pipeline.fit_team_classifier(Path('unused'), object(), pipeline.Settings(), {})
        self.assertIs(result, classifier.return_value)
        self.assertEqual(len(result.fit.call_args.args[0]), 5)

    def test_unknown_team_is_not_converted_into_team_a_or_b(self):
        detections = pd.DataFrame([dict(frame=f, track_id=1, cls=pipeline.PLAYER,
                                        team_vote=np.nan, x=30.) for f in range(12)])
        info = metrics.assign_roles_and_teams(detections)
        self.assertTrue(pd.isna(info.loc[1, 'team_label']))
        self.assertEqual(info.loc[1, 'label'], '?01')

    def test_empty_detections_raise_useful_error(self):
        with self.assertRaisesRegex(metrics.CalibrationNeeded, 'No se han detectado jugadores'):
            metrics.compute(pd.DataFrame(), pd.DataFrame(), None, {'fps': 30})


if __name__ == '__main__':
    unittest.main()
