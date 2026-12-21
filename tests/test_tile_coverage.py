"""Cobertura real del mosaico en las dos dimensiones."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analytics import pipeline


class TileCoverage(unittest.TestCase):
    def test_offsets_cover_borders_and_interior(self):
        for length in (100, 1024, 1280, 1281, 1920, 6500):
            offsets = pipeline.tile_offsets(length, 1280, 1024)
            self.assertEqual(offsets[0], 0)
            self.assertEqual(offsets[-1], max(0, length - 1280))
            self.assertEqual(len(offsets), len(set(offsets)))
            self.assertTrue(all(b - a <= 1280 for a, b in zip(offsets, offsets[1:])))
        for bad in ((0, 1280, 1024), (100, 0, 1), (100, 10, 11)):
            with self.assertRaises(ValueError):
                pipeline.tile_offsets(*bad)

    def test_detection_visits_bottom_right_of_vertical_image(self):
        frame = np.zeros((1920, 1600, 3), np.uint8)
        frame[-1, -1, 0] = 255
        seen = []
        def detector(view, **kwargs):                # acepta una tesela o la lista entera (lote)
            views = view if isinstance(view, list) else [view]
            seen.extend(views)
            return [object() for _ in views]
        empty = pipeline.sv.Detections.empty()
        settings = SimpleNamespace(tiles='on', imgsz=1024, det_conf=.1, multiscale=False)
        with patch.object(pipeline.sv.Detections, 'from_ultralytics', return_value=empty):
            result = pipeline.detect(detector, frame, settings, {})
        self.assertEqual(len(result), 0)
        self.assertTrue(any(view[-1, -1, 0] == 255 for view in seen))
        self.assertEqual(len(seen), 4)
        seen.clear()
        with patch.object(pipeline.sv.Detections, 'from_ultralytics', return_value=empty):
            pipeline.detect(detector, frame, settings, {}, tile_size=640)
        self.assertTrue(any(view[-1, -1, 0] == 255 for view in seen))
        self.assertEqual(len(seen), 12)
        # con varias escalas: las teselas y, además, el fotograma entero (jugadores cerca de la cámara)
        seen.clear()
        settings.multiscale = True
        with patch.object(pipeline.sv.Detections, 'from_ultralytics', return_value=empty):
            pipeline.detect(detector, frame, settings, {})
        self.assertEqual(len(seen), 5)
        self.assertEqual(seen[-1].shape, frame.shape)


if __name__ == '__main__':
    unittest.main()
