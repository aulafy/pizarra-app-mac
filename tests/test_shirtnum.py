"""Reglas de aceptación de dorsales leídos (analytics/shirtnum.py)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analytics.official import amateur_number_names  # noqa: E402
from analytics.shirtnum import span, spread_order, verdict  # noqa: E402


def test_verdict():
    assert verdict([None, 6, 6, 6])[0] == 6
    assert verdict([3, 3, 3])[0] == 3
    assert verdict([7, 14, 14, 14])[0] is None          # una en contra con solo 3 a favor: dudoso
    assert verdict([14, 14, 14, 14, 7])[0] == 14         # 4 a favor y una en contra: vale
    assert verdict([None, 3, 3, 3, 4, 4])[0] is None     # el track pasa del 3 al 4 tras un cruce
    assert verdict([None, None])[0] is None
    assert verdict([5, 5])[0] is None


def test_spread_order():
    assert spread_order(6)[:3] == [0, 5, 2]
    assert sorted(spread_order(6)) == list(range(6))
    assert spread_order(1) == [0] and spread_order(2) == [0, 1]
    for n in range(1, 10):
        assert sorted(spread_order(n)) == list(range(n))


def test_span():
    # sin lecturas en contra: la ventana entera
    assert span([3, 3, 3], [10, 20, 30], 3, 0, 40) == (0, 40)
    # una en contra al final: hasta el punto medio
    assert span([3, 3, 3, 3, 4], [10, 12, 14, 16, 30], 3, 0, 40) == (0, 23)
    assert span([4, 3, 3, 3, 3], [2, 10, 12, 14, 16], 3, 0, 40) == (6, 40)


def test_amateur_names_use_span():
    nums = {"5:0-40": dict(num=3, team="A", f0=0, f1=40, s0=0, s1=23, tid=5),
            "6:0-40": dict(num=8, team="B", f0=0, f1=40, tid=6)}
    out = amateur_number_names(nums, None)
    assert out[5] == [[0, 23, "#3", "A"]]
    assert out[6] == [[0, 40, "#8", "B"]]
    out = amateur_number_names(nums, {"A": [{"num": 3, "name": "Javi"}]})
    assert out[5] == [[0, 23, "3 Javi", "A"]] and 6 in out      # sin plantilla del B: «#8»


def test_limit_amateur_names():
    from analytics.official import limit_amateur_names
    fps = 10.0
    t = dict(x=[0.0] * 3000, f0=0, pseg=[[0, 2999, "#3", 1]], num_segs=[[1000, 1060, "#3"], [1400, 1460, "#3"]])
    limit_amateur_names([t], fps, ext_s=20, fill_s=60)
    segs = t["pseg"]
    assert segs[0] == [0, 799, None, 0]                       # nada antes de 20 s de la primera lectura
    assert [800, 999, "#3", 0] in segs                         # probable antes de leerlo
    assert [1000, 1460, "#3", 1] in segs                       # seguro entre dos lecturas a 34 s
    assert [1461, 1660, "#3", 0] in segs and segs[-1] == [1661, 2999, None, 0]
