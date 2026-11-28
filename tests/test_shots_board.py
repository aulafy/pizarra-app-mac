"""Goles según el marcador de la retransmisión: el gol es el último tiro de ese equipo antes de que cambie el marcador
(no el primero, ni uno del otro equipo); sin cambios en el marcador no hay goles."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analytics.shots import apply_board  # noqa: E402

FPS = 25.0


def shot(team, t, outcome):
    f = int(t * FPS)
    return dict(team=team, frame=f, t=t, end=f + 10, outcome=outcome)


res = dict(shots=[shot("B", 40, "gol"), shot("A", 72, "a_puerta"), shot("B", 268, "a_puerta")], summary={})
board = dict(available=True, score=[dict(frame=0, score=[0, 1]), dict(frame=3525, score=[1, 1])],
             goals=[dict(side=0, team="A", shown_frame=3525, last_old_frame=2925, score=[1, 1])])
r = apply_board(res, board, FPS)
out = [(s["team"], s["t"], s["outcome"]) for s in r["shots"]]
assert out == [("B", 40, "a_puerta"), ("A", 72, "gol"), ("B", 268, "a_puerta")], out
assert r["summary"]["A"]["goals"] == 1 and r["summary"]["B"]["goals"] == 0

# gol sin tiro detectado: se añade igualmente, sin contar como tiro
res = dict(shots=[shot("B", 10, "fuera")], summary={})
board = dict(available=True, score=[dict(frame=0, score=[0, 0]), dict(frame=2500, score=[0, 1])],
             goals=[dict(side=1, team="B", shown_frame=2500, score=[0, 1])])
r = apply_board(res, board, FPS)
assert r["summary"]["B"] == dict(shots=1, on_target=0, goals=1), r["summary"]
assert [s["outcome"] for s in r["shots"]] == ["fuera", "gol"] and r["shots"][1].get("approx")

# marcador sin cambios: un "gol" por tiro + saque de centro era falso
res = dict(shots=[shot("A", 50, "gol")], summary={})
r = apply_board(res, dict(available=True, score=[dict(frame=0, score=[2, 0])], goals=[]), FPS)
assert r["shots"][0]["outcome"] == "a_puerta" and r["summary"]["A"]["goals"] == 0
print("ok")
