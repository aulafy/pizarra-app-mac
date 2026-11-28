"""Eventos: un balón disputado (el rival lo "toca" un instante y vuelve) no son dos pérdidas; si cambió de jugador
del mismo equipo queda como pase. Una pérdida de verdad (el rival se queda el balón) se mantiene."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analytics.metrics import _merge_contested  # noqa: E402

FPS = 25.0
team = {"A1": "A", "A2": "A", "B1": "B", "B2": "B"}


def ev(f, kind, a, b):
    return dict(frame=f, time_s=f / FPS, type=kind, from_label=a, to_label=b, team=team[a])


# A1 → B1 (0,8 s) → A2: disputado, queda pase A1 → A2
out = _merge_contested([ev(100, "turnover", "A1", "B1"), ev(120, "turnover", "B1", "A2")], team, FPS)
assert [(e["type"], e["from_label"], e["to_label"]) for e in out] == [("pass", "A1", "A2")], out
# A1 → B1 → A1: disputado y vuelve al mismo: nada
out = _merge_contested([ev(100, "turnover", "A1", "B1"), ev(130, "turnover", "B1", "A1")], team, FPS)
assert out == [], out
# A1 → B1 y B1 → B2 (el rival se la queda y la pasa): pérdida de verdad
out = _merge_contested([ev(100, "turnover", "A1", "B1"), ev(140, "pass", "B1", "B2")], team, FPS)
assert [e["type"] for e in out] == ["turnover", "pass"], out
# vuelta pasados 3 s: dos pérdidas reales
out = _merge_contested([ev(100, "turnover", "A1", "B1"), ev(100 + int(3 * FPS), "turnover", "B1", "A2")], team, FPS)
assert [e["type"] for e in out] == ["turnover", "turnover"], out
print("ok")
