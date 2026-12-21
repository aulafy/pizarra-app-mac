"""tools/dataset_equipos.etiquetas: correcciones del entrenador y tramos largos confirmados."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from dataset_equipos import auto, etiquetas  # noqa: E402

T = [dict(label="A1", team="A", role="player", n=300), dict(label="B2", team="B", role="player", n=300),
     dict(label="A3", team="A", role="goalkeeper", n=300), dict(label="R4", team=None, role="referee", n=100),
     dict(label="A5", team="A", role="player", n=50)]
D = dict(tracks=T)

assert [auto(t) for t in T] == ["A", "B", "GK", "REF", "A"]
assert etiquetas(D, {}, False) == {}                                   # sin revisar: nada
e = etiquetas(D, {"A1": "B"}, False)
assert e[0] == ("B", True)                                              # corregido
assert e[1] == ("B", False) and e[2] == ("GK", False)                  # largos sin tocar: confirmados
assert 3 not in e and 4 not in e                                        # cortos fuera
assert etiquetas(D, {"A1": "B"}, True) == {0: ("B", True)}             # solo corregidos
assert etiquetas(D, {"__revisado__": "X"}, False).keys() == {0, 1, 2}  # --todos
print("ok")
