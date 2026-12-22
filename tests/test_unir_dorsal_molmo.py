"""unir_dorsal acepta los dorsales desempatados por Molmo3 (src=molmo3, agree2 ≥ 2, others2 == 0) y no los dudosos."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.unir_dorsal import grupos  # noqa: E402

dets = pd.DataFrame(dict(track_id=[1] * 10 + [2] * 10, frame=list(range(10)) + list(range(100, 110))))
propio = dict(tid=1, num=8, team="A", agree=3, others=0, fr=[1, 2, 3], reads=[8, 8, 8])
molmo = dict(tid=2, num=8, team="A", agree=1, others=1, src="molmo3", agree2=3, others2=0,
             fr=[100, 101, 102], reads=[8, 5, None], segundo=[8, 8, 8])
m, _ = grupos(dets, {"a": propio, "b": molmo})
assert m and m.get(2) == m.get(1, 1), m
duda = dict(molmo, others2=1)
m, _ = grupos(dets, {"a": propio, "b": duda})
assert not m, m
sin = {k: v for k, v in molmo.items() if k != "src"}
m, _ = grupos(dets, {"a": propio, "b": sin})
assert not m, m
print("ok")

# revisión de Codex: confirmación de Molmo3 incompleta o incoherente, dorsal vacío, CSV vacío, cortar con Molmo3
from tools.unir_dorsal import confirmada, cortar  # noqa: E402
assert not confirmada({k: v for k, v in molmo.items() if k != "segundo"})        # sin las lecturas del segundo
assert not confirmada({k: v for k, v in molmo.items() if k != "others2"})        # sin las contrarias del segundo
assert not confirmada(dict(molmo, segundo=[5, 5, 5]))                             # sus lecturas no dicen ese número
assert not confirmada(dict(propio, num=float("nan"))) and not confirmada(dict(propio, num=None))
assert cortar(dets.iloc[0:0].copy(), {"a": dict(propio, f0=1, f1=3)}) == 0
d2 = pd.DataFrame(dict(track_id=[1] * 20, frame=list(range(20))))
w7 = dict(tid=1, f0=0, f1=5, num=7, team="A", agree=3, others=0, fr=[1, 2, 3], reads=[7, 7, 7])
w10 = dict(tid=1, f0=12, f1=18, num=10, team="A", agree=1, others=1, src="molmo3", agree2=2, others2=0,
           fr=[13, 14], reads=[10, 4], segundo=[10, 10])
assert cortar(d2, {"a": w7, "b": w10}) == 1 and d2["track_id"].nunique() == 2
print("ok revisión")
