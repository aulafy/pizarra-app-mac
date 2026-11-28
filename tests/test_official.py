"""Alineaciones oficiales: plantilla por sitio (laterales por fuera, izquierda a lateral +), emparejamiento con los
puestos detectados, cambios por minuto, goles en el descuento con la hora real y un nombre por jugador a la vez."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analytics import official as OF  # noqa: E402


def P(i, num, last, pos, starter=True):
    return dict(jersey=str(num), starter=starter, position=dict(abbreviation=pos), formationPlace=0,
                athlete=dict(id=str(i), displayName=f"X {last}", lastName=last))


roster = [P(1, 1, "Gk", "G"), P(2, 2, "Rb", "RB"), P(3, 5, "Rcb", "CD-R"), P(4, 4, "Lcb", "CD-L"), P(5, 3, "Lb", "LB"),
          P(6, 6, "Rdm", "RM"), P(7, 8, "Ldm", "LM"), P(8, 7, "Rw", "AM-R"), P(9, 10, "Am", "AM"), P(10, 11, "Lw", "AM-L"),
          P(11, 9, "St", "F"), P(12, 14, "Sub", "SUB", starter=False)]
summary = dict(rosters=[dict(team=dict(displayName="Home FC"), homeAway="home", formation="4-2-3-1", roster=roster),
                        dict(team=dict(displayName="Away FC"), homeAway="away", formation="4-2-3-1", roster=roster)],
               keyEvents=[dict(type=dict(text="Kickoff", type="kickoff"), period=dict(number=1), clock=dict(value=0),
                               wallclock="2026-01-01T12:00:00Z", participants=[]),
                          dict(type=dict(text="Goal - Header", type="goal"), period=dict(number=1), scoringPlay=True,
                               clock=dict(value=2700, displayValue="45'+2'"), wallclock="2026-01-01T12:46:45Z",
                               team=dict(displayName="Home FC"), participants=[dict(athlete=dict(id="11"))]),
                          dict(type=dict(text="Substitution", type="substitution"), period=dict(number=2),
                               clock=dict(value=3669, displayValue="62'"), team=dict(displayName="Home FC"),
                               participants=[dict(athlete=dict(id="12")), dict(athlete=dict(id="10"))])])
data = OF.parse(summary); data["side"] = {"A": 0, "B": 1}
st = [p for p in data["teams"][0]["players"] if p["starter"]]
tpl = OF.template(st, "4-2-3-1")
assert tpl["2"][1] < tpl["3"][1] < 0 < tpl["4"][1] < tpl["5"][1], tpl          # RB < CD-R < 0 < CD-L < LB
assert tpl["10"][1] > 0 > tpl["8"][1] and tpl["11"][0] > tpl["9"][0] > tpl["6"][0] > tpl["2"][0]
roles = [dict(name=n, rel=r) for n, r in [("Lateral derecho", [-9, -20]), ("Central derecho", [-11, -6]),
                                          ("Central izquierdo", [-11, 6]), ("Lateral izquierdo", [-9, 20]),
                                          ("Pivote derecho", [-3, -6]), ("Pivote izquierdo", [-3, 6]),
                                          ("Extremo derecho", [5, -18]), ("Mediapunta", [5, 0]),
                                          ("Extremo izquierdo", [5, 18]), ("Delantero centro", [11, 0])]]
a = OF.assign(st, "4-2-3-1", roles)
assert a["Lateral izquierdo"] == "5" and a["Extremo izquierdo"] == "10" and a["Delantero centro"] == "11", a
tl = OF.timeline(data, "A", a)
assert OF.holder(tl, "Extremo izquierdo", 2, 3600) == "10" and OF.holder(tl, "Extremo izquierdo", 2, 3700) == "12"
g = OF.goals(data)
assert len(g) == 1 and g[0]["team"] == "A" and abs(g[0]["t_s"] - (46 * 60 + 45)) < 1, g   # descuento: hora real
assert OF.name_score("Inglaterra", "England") == 1.0 and OF.name_score("Manchester City", "Manchester United") < 0.75
# un nombre a la vez
tracks = [dict(track_id=1, team="A", role="player", f0=0, x=[1.0] * 50, y=[1.0] * 50, pname="9 St"),
          dict(track_id=2, team="A", role="player", f0=10, x=[2.0] * 50, y=[2.0] * 50, pname="9 St")]
OF.resolve_conflicts(tracks, {1: [(12, "Delantero centro")], 2: [(12, "Mediapunta")]},
                     {("A", "9 St"): "Delantero centro"}, lambda k, r, f: "10 Am" if r == "Mediapunta" else None, 25.0)
OF.dedupe_segments(tracks)


def name_at(t, f):
    for a_, b_, nm, *_ in t.get("pseg") or []:
        if a_ <= f - t["f0"] <= b_:
            return nm
for f in range(10, 50, 2):
    names = [name_at(t, f) for t in tracks if name_at(t, f)]
    assert len(names) == len(set(names)), (f, names)
assert all(len(sg) == 4 for t in tracks for sg in t["pseg"])     # 4.º campo: confirmado (dorsal) o probable
print("ok oficiales")
