import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serve import _dorsal_global


def test_identidad_del_resumen():
    base = dict(n=6, pname="#10", pname_src="dorsal")
    for segments in ([], [[0, 5, "#10", 0]], [[0, 1, "#10", 1]], [[0, 2, "#10", 1], [3, 5, "#4", 1]],
                     [[0, 2, "#10", 1], [4, 5, "#10", 0]]):
        assert _dorsal_global(dict(base, pseg=segments)) is None
    assert _dorsal_global(dict(base, pseg=[[0, 2, "#10", 1], [3, 5, "#10", 0]])) == "#10"

if __name__ == "__main__":
    test_identidad_del_resumen()
