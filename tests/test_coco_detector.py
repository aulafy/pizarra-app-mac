"""El detector COCO devuelve las clases del detector de roboflow (persona -> jugador, balón -> balón)."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analytics import pipeline


class FakeYolo:
    def __init__(self, rows):
        self.rows, self.kwargs = rows, None

    def __call__(self, img, **kw):
        self.kwargs = kw
        with torch.inference_mode():                       # como Ultralytics: tensores de inferencia
            data = torch.tensor(self.rows, dtype=torch.float32)
        return [SimpleNamespace(boxes=SimpleNamespace(data=data), names={0: "person", 32: "sports ball"})]


class CocoDetector(unittest.TestCase):
    def test_maps_classes_and_filters(self):
        fake = FakeYolo([[0, 0, 10, 20, 0.9, 0], [5, 5, 7, 7, 0.4, 32]])
        r = pipeline.CocoDetector(fake, "cpu")(object(), conf=0.1, imgsz=1024, half=False)[0]
        self.assertEqual(r.boxes.data[:, 5].tolist(), [pipeline.PLAYER, pipeline.BALL])
        self.assertEqual(fake.kwargs["classes"], [0, 32])
        self.assertEqual(fake.kwargs["conf"], 0.1)
        self.assertEqual(fake.kwargs["imgsz"], 1024)      # respeta --imgsz
        self.assertIs(fake.kwargs["half"], False)        # respeta half del llamante
        self.assertEqual(r.names[pipeline.BALL], "ball")

    def test_missing_weights_no_download(self):
        with self.assertRaises(FileNotFoundError) as cm:
            pipeline.coco_weights_path("no-such-coco-weights.pt")
        self.assertIn("models", str(cm.exception))

    def test_default_is_football(self):
        self.assertEqual(pipeline.Settings().detector, "football")


if __name__ == "__main__":
    unittest.main()
