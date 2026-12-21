"""La biblioteca enseña la misma posesión que el análisis y el informe, o no la enseña."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analytics.posesion import contar, resumen  # noqa: E402

T = [dict(label="A1", team="A"), dict(label="B1", team="B"), dict(label="R", team=None)]
C = contar(T, [0] * 6 + [1] * 2 + [2] * 2 + [-1] * 10)
r = resumen(C, {})
assert r == dict(possession={"A": 75.0, "B": 25.0}, possession_share=.4, teams_doubtful=False), r
assert resumen(C, {}, {"track_roles": {"A1": "B"}})["possession"] == {"A": 0.0, "B": 100.0}
assert resumen(C, {}, {"track_roles": {"B1": "X", "R": "GK"}})["possession"] == {"A": 100.0, "B": 0.0}
assert resumen(contar(T, [-1] * 5), {})["possession"] is None              # sin datos no es un 0 %
assert resumen(contar(T, [0] * 9 + [-1] * 91), {})["possession"] is None    # un 9 % del tiempo no da un reparto
assert resumen(contar(T, [0] * 10 + [-1] * 90), {})["possession"] == {"A": 100.0, "B": 0.0}
web = Path(__file__).resolve().parents[1] / "web/assets"
assert "const POSS_MIN = 0.1;" in (web / "common.js").read_text() and "assigned>=.1*(end-first)" in (web / "coach.js").read_text()
malo = {"team_relabel": {"agree": .36}}
assert resumen(C, malo)["possession"] is None and resumen(C, malo)["teams_doubtful"]
assert resumen(C, malo, {"teams_checked": True})["possession"] == {"A": 75.0, "B": 25.0}
print("posesión: ok")
