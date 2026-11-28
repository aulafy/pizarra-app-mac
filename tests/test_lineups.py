"""Alineaciones del grafismo: se leen dorsal, nombre y sitio; la abreviatura del marcador encaja con el título del
equipo; y cada jugador del dibujo va al puesto detectado que ocupa su sitio."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analytics.lineups import abbr_matches, assign_to_roles, parse  # noqa: E402

# panel como el de Sky (coordenadas en píxeles del panel): un equipo arriba, otro abajo
toks = [("LIVERPOOL", 1, (95, 39, 250, 64)), ("9 Firmino", 1, (205, 129, 285, 149)), ("20 Jota", 1, (83, 156, 144, 174)),
        ("11 Salah", 1, (341, 155, 414, 174)), ("19 Elliott", 1, (76, 257, 150, 278)), ("6 Thiago", 1, (341, 257, 416, 278)),
        ("3 Fabinho", 1, (205, 282, 287, 303)), ("26 Robertson", 1, (59, 379, 167, 398)), ("7 Milner", 1, (346, 382, 410, 398)),
        ("4 van Dijk", 1, (128, 450, 211, 469)), ("2 Gomez", 1, (285, 450, 359, 467)), ("1 Alisson", 1, (209, 499, 284, 519)),
        ("MAN CITY", 1, (95, 560, 230, 583)), ("9 Haaland", 1, (202, 651, 288, 668)), ("47 Foden", 1, (76, 676, 152, 695)),
        ("20 Silva", 1, (346, 676, 409, 695)), ("8 Gündogan", 1, (61, 776, 164, 799)), ("17 De Bruyne", 1, (326, 778, 431, 799)),
        ("16 Rodri", 1, (202, 803, 290, 825)), ("6 Aké", 1, (89, 900, 138, 920)), ("7 Cancelo", 1, (335, 899, 418, 920)),
        ("25 Akanji", 1, (131, 969, 208, 989)), ("3 Dias", 1, (294, 967, 348, 989)), ("31 Ederson", 1, (202, 1019, 291, 1039)),
        ("sky sport", 1, (10, 1050, 80, 1070))]
teams = parse(toks)
assert [(t["title"], len(t["players"])) for t in teams] == [("LIVERPOOL", 11), ("MAN CITY", 11)], teams
assert abbr_matches("MCI", "MAN CITY") and abbr_matches("LIV", "LIVERPOOL") and not abbr_matches("LIV", "MAN CITY")

# posiciones normalizadas como las de lineups.find y puestos detectados de un 4-3-3
from analytics import lineups as L  # noqa: E402
t = teams[0]
xs = [p["x"] for p in t["players"]]; ys = [p["y"] for p in t["players"]]
cx, w = (min(xs) + max(xs)) / 2, (max(xs) - min(xs)) / 2
for p in t["players"]:
    p["u"] = (cx - p["x"]) / w; p["v"] = (max(ys) - p["y"]) / (max(ys) - min(ys))
gk = min(t["players"], key=lambda p: p["v"])
for p in t["players"]:
    p["gk"] = p is gk
roles = [dict(name="Delantero centro", rel=[20, 0]), dict(name="Extremo izquierdo", rel=[17, 18]),
         dict(name="Extremo derecho", rel=[17, -18]), dict(name="Interior izquierdo", rel=[3, 10]),
         dict(name="Interior derecho", rel=[3, -10]), dict(name="Mediocentro", rel=[-2, 0]),
         dict(name="Lateral izquierdo", rel=[-10, 22]), dict(name="Lateral derecho", rel=[-10, -22]),
         dict(name="Central izquierdo", rel=[-15, 7]), dict(name="Central derecho", rel=[-15, -7])]
m = assign_to_roles(t, roles)
assert m["Delantero centro"] == "9 Firmino" and m["Extremo derecho"] == "11 Salah" and m["Extremo izquierdo"] == "20 Jota"
assert m["Lateral izquierdo"] == "26 Robertson" and m["Central derecho"] == "2 Gomez" and m["Mediocentro"] == "3 Fabinho", m
print("ok")
