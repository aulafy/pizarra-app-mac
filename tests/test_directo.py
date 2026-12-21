"""La vista en directo enseña lo detectado, no repite imágenes demasiado seguidas y nunca para el análisis."""
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analytics.directo import Directo  # noqa: E402

d = SimpleNamespace(xyxy=np.array([[10, 10, 50, 90], [60, 10, 90, 90], [5, 5, 9, 9], [0, 0, 5, 5]], float),
                    class_id=np.array([2, 1, 0, 2]), confidence=np.array([.9, .8, .5, .1]))
img = np.zeros((1080, 1920, 3), np.uint8)
with tempfile.TemporaryDirectory() as t:
    v = Directo("p", 25, 1000, carpeta=Path(t))
    v(250, img, d); v.hilo.join()
    s = json.loads((Path(t) / "p_live.json").read_text())
    assert (s["players"], s["ball"], s["time_s"], s["progress"]) == (2, True, 10.0, .25), s
    assert (Path(t) / "p_live.jpg").stat().st_size > 1000 and img.sum() == 0        # no pinta sobre el fotograma del análisis
    v(251, img, d); assert json.loads((Path(t) / "p_live.json").read_text())["frame"] == 250
    assert not list(Path(t).glob(".*"))
v = Directo("p", 25, 1000, carpeta=Path("/no/existe")); v(0, img, d); v.hilo.join()       # sin disco: avisa y sigue
print("vista en directo: ok")
