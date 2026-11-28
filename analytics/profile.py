"""Perfil del partido: medidas del campo, formato y categoría. Sustituye los valores fijos de fútbol 11 profesional
(105 x 68 m, 11 jugadores, umbrales de velocidad de adultos) para que el análisis valga en fútbol amateur.

Se guarda en la ficha del partido (web/data/matches.json → match["profile"]) y se copia en meta.json al analizar.
Si no hay perfil, se usa fútbol 11 de 105 x 68 (lo de siempre): los partidos ya analizados no cambian.

Medidas por formato: valores TÍPICOS (reglamento español de fútbol 11, 8, 7 y sala). Los campos amateur varían:
lo mejor es medir el campo y escribir largo y ancho reales; las áreas y la portería se pueden ajustar también.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, replace

# Formatos: medidas típicas (m). area = área grande; goal_area = área pequeña; goal = ancho de la portería.
FORMATS = {
    "f11": dict(label="Fútbol 11", players=11, length=105.0, width=68.0, box_depth=16.5, box_width=40.32,
                goal_area_depth=5.5, goal_area_width=18.32, goal_width=7.32, penalty_spot=11.0, centre_radius=9.15),
    "f8": dict(label="Fútbol 8", players=8, length=68.0, width=48.0, box_depth=13.0, box_width=30.0,
               goal_area_depth=5.0, goal_area_width=12.0, goal_width=6.0, penalty_spot=9.0, centre_radius=6.0),
    "f7": dict(label="Fútbol 7", players=7, length=60.0, width=40.0, box_depth=12.0, box_width=26.0,
               goal_area_depth=4.0, goal_area_width=10.0, goal_width=6.0, penalty_spot=9.0, centre_radius=6.0),
    "sala": dict(label="Fútbol sala", players=5, length=40.0, width=20.0, box_depth=6.0, box_width=15.16,
                 goal_area_depth=0.0, goal_area_width=0.0, goal_width=3.0, penalty_spot=6.0, centre_radius=3.0),
}

# Umbrales de intensidad (km/h). Adultos: los de la literatura profesional (19,8 / 25,2). Categorías inferiores:
# aproximaciones prudentes; el club puede ajustarlos en la ficha.
SPEED_BANDS = {
    "adult": dict(label="Adultos", high=19.8, sprint=25.2),
    "u18": dict(label="Juvenil (16-18)", high=19.0, sprint=24.0),
    "u16": dict(label="Cadete (14-16)", high=18.0, sprint=22.5),
    "u14": dict(label="Infantil (12-14)", high=16.5, sprint=21.0),
    "u12": dict(label="Alevín (10-12)", high=15.0, sprint=19.0),
}


@dataclass(frozen=True)
class Pitch:
    format: str = "f11"
    players: int = 11
    length: float = 105.0
    width: float = 68.0
    box_depth: float = 16.5
    box_width: float = 40.32
    goal_area_depth: float = 5.5
    goal_area_width: float = 18.32
    goal_width: float = 7.32
    penalty_spot: float = 11.0
    centre_radius: float = 9.15
    age_group: str = "adult"
    high_kmh: float = 19.8
    sprint_kmh: float = 25.2
    line_color: str = "white"          # color de las líneas del campo que se juega (F7 sobre campo de F11: a menudo azul)
    layout: str = "own"                # "own": campo propio · "across": cruzado sobre un campo de F11 (porterías en sus
                                       # bandas, mismo centro; la línea central del F11 une las dos porterías)
    extra: dict = field(default_factory=dict)

    # ---- atajos que usa el análisis ----
    @property
    def L(self) -> float:
        return self.length

    @property
    def W(self) -> float:
        return self.width

    @property
    def half(self) -> float:
        return self.length / 2

    @property
    def post(self) -> float:
        """Medio ancho de la portería."""
        return self.goal_width / 2

    @property
    def box_x(self) -> float:
        """x de la línea del área grande de la portería de x = L."""
        return self.length - self.box_depth

    @property
    def box_half_w(self) -> float:
        return self.box_width / 2

    @property
    def final_third(self) -> float:
        return self.length * 2 / 3

    def scale(self) -> float:
        """Escala respecto a fútbol 11 (para distancias de reglas tácticas: 30 m en F11 ≈ 17 m en F7)."""
        return math.sqrt((self.length * self.width) / (105.0 * 68.0))

    def min_visible(self, share: float, at_least: int = 3) -> int:
        """Mínimo de jugadores de campo visibles para una regla: una proporción del equipo, no un número fijo."""
        return max(at_least, int(round(share * (self.players - 1))))

    def spots(self) -> list[tuple[float, float]]:
        """Puntos donde el balón puede quedarse quieto de verdad (córners, centro, penaltis)."""
        L, W = self.length, self.width
        return [(0, 0), (0, W), (L, 0), (L, W), (L / 2, W / 2), (self.penalty_spot, W / 2), (L - self.penalty_spot, W / 2)]

    def to_dict(self) -> dict:
        return asdict(self)


DEFAULT = Pitch()
LINE_COLORS = ("white", "blue", "yellow", "red")
LAYOUTS = ("own", "across")
HOST_R = 9.15                                             # círculo central del campo de F11 que lo acoge


def across_transform(pitch) -> "list[list[float]]":
    """Campo de F11 (centro en 52,5 / 34; su línea central en x = 52,5) → campo cruzado de este partido:
    mismo centro, girado 90° (la línea central del F11 pasa a ser el eje largo, de portería a portería)."""
    return [[0.0, 1.0, pitch.length / 2 - 34.0], [-1.0, 0.0, 52.5 + pitch.width / 2], [0.0, 0.0, 1.0]]


def from_profile(p: dict | None) -> Pitch:
    """Ficha → Pitch, validando. Sin perfil: fútbol 11 de 105 x 68 (comportamiento de siempre)."""
    p = p or {}
    fmt = p.get("format") if p.get("format") in FORMATS else "f11"
    base = dict(FORMATS[fmt]); base.pop("label")
    age = p.get("age_group") if p.get("age_group") in SPEED_BANDS else "adult"
    bands = SPEED_BANDS[age]

    def num(k, lo, hi, default):
        try:
            v = float(p.get(k))
        except (TypeError, ValueError):
            return default
        return v if lo <= v <= hi else default

    pitch = Pitch(format=fmt, age_group=age, high_kmh=num("high_kmh", 8, 30, bands["high"]),
                  sprint_kmh=num("sprint_kmh", 10, 40, bands["sprint"]), **base)
    pitch = replace(pitch,
                    players=int(num("players", 3, 11, base["players"])),
                    length=num("length", 20, 130, base["length"]), width=num("width", 12, 100, base["width"]),
                    box_depth=num("box_depth", 0, 25, base["box_depth"]), box_width=num("box_width", 0, 60, base["box_width"]),
                    goal_width=num("goal_width", 2, 8, base["goal_width"]),
                    centre_radius=num("centre_radius", 1, 10, base["centre_radius"]))
    if p.get("layout") in LAYOUTS:
        pitch = replace(pitch, layout=p["layout"])
    if p.get("line_color") in LINE_COLORS:
        pitch = replace(pitch, line_color=p["line_color"])
    if pitch.width >= pitch.length:                       # largo siempre el lado mayor
        pitch = replace(pitch, length=pitch.width, width=pitch.length)
    return pitch


def from_meta(meta: dict | None) -> Pitch:
    """Del meta.json de un análisis (lo que se usó). Partidos antiguos sin perfil: 105 x 68."""
    meta = meta or {}
    if meta.get("profile"):
        return from_profile(meta["profile"])
    L, W = (meta.get("pitch_m") or [105.0, 68.0])[:2]
    return replace(DEFAULT, length=float(L), width=float(W))


def normalize(p: dict | None) -> dict:
    """Para guardar en la ficha desde la web: solo campos conocidos y válidos."""
    pitch = from_profile(p)
    keys = ("format", "players", "length", "width", "box_depth", "box_width", "goal_width", "age_group",
            "high_kmh", "sprint_kmh", "line_color", "layout", "centre_radius")
    return {k: getattr(pitch, k) for k in keys}


def sports_config(pitch: Pitch):
    """Plantilla de puntos del campo para la calibración (roboflow sports), en cm."""
    from sports.configs.soccer import SoccerPitchConfiguration
    return SoccerPitchConfiguration(length=int(pitch.length * 100), width=int(pitch.width * 100),
                                    penalty_box_length=int(pitch.box_depth * 100), penalty_box_width=int(pitch.box_width * 100),
                                    goal_box_length=int(max(pitch.goal_area_depth, 0.1) * 100),
                                    goal_box_width=int(max(pitch.goal_area_width, 0.1) * 100),
                                    centre_circle_radius=int(pitch.centre_radius * 100),
                                    penalty_spot_distance=int(pitch.penalty_spot * 100))


def landmarks(pitch: Pitch) -> dict:
    """Puntos y líneas de referencia para la calibración manual, con las medidas de ESTE campo (mismos ids que
    web/assets/landmarks.json, que es la versión de fútbol 11). Sin área pequeña (sala), no hay puntos ga_*."""
    import math
    L, W = pitch.length, pitch.width
    bd, bh = pitch.box_depth, pitch.box_width / 2
    gd, gh = pitch.goal_area_depth, pitch.goal_area_width / 2
    ps, R = pitch.penalty_spot, pitch.centre_radius
    cy = W / 2
    pts = [("c_tl", 0, 0, "Córner arriba a la izquierda", "Córners"), ("c_bl", 0, W, "Córner abajo a la izquierda", "Córners"),
           ("c_tr", L, 0, "Córner arriba a la derecha", "Córners"), ("c_br", L, W, "Córner abajo a la derecha", "Córners")]
    for side, x0, s in (("l", 0.0, 1), ("r", L, -1)):
        grp = "Área izquierda" if side == "l" else "Área derecha"
        if bd > 0:
            pts += [(f"pb_{side}_gt", x0, cy - bh, "Área grande: esquina en la línea de gol (lejos)", grp),
                    (f"pb_{side}_ft", x0 + s * bd, cy - bh, "Área grande: esquina del frontal (lejos)", grp),
                    (f"pb_{side}_fb", x0 + s * bd, cy + bh, "Área grande: esquina del frontal (cerca)", grp),
                    (f"pb_{side}_gb", x0, cy + bh, "Área grande: esquina en la línea de gol (cerca)", grp)]
        if gd > 0 and gh > 0:
            pts += [(f"ga_{side}_gt", x0, cy - gh, "Área pequeña: esquina en la línea de gol (lejos)", grp),
                    (f"ga_{side}_ft", x0 + s * gd, cy - gh, "Área pequeña: esquina del frontal (lejos)", grp),
                    (f"ga_{side}_fb", x0 + s * gd, cy + gh, "Área pequeña: esquina del frontal (cerca)", grp),
                    (f"ga_{side}_gb", x0, cy + gh, "Área pequeña: esquina en la línea de gol (cerca)", grp)]
        pts.append((f"ps_{side}", x0 + s * ps, cy, "Punto de penalti", grp))
        if bd > ps and R > bd - ps:
            dy = math.sqrt(R * R - (bd - ps) ** 2)
            pts += [(f"arc_{side}_t", x0 + s * bd, cy - dy, "Media luna: corte con el área (lejos)", grp),
                    (f"arc_{side}_b", x0 + s * bd, cy + dy, "Media luna: corte con el área (cerca)", grp)]
    pts += [("mid_t", L / 2, 0, "Medio campo: banda del fondo", "Medio campo"), ("mid_b", L / 2, W, "Medio campo: banda cercana", "Medio campo"),
            ("cc_t", L / 2, cy - R, "Círculo central: arriba", "Medio campo"), ("cc_b", L / 2, cy + R, "Círculo central: abajo", "Medio campo"),
            ("center", L / 2, cy, "Centro del campo", "Medio campo"), ("cc_l", L / 2 - R, cy, "Círculo central: izquierda", "Medio campo"),
            ("cc_r", L / 2 + R, cy, "Círculo central: derecha", "Medio campo")]
    lines = [("ln_banda_lejos", "y", 0.0, [[0, 0], [L, 0]], "Banda del fondo (lejos de la cámara)"),
             ("ln_banda_cerca", "y", W, [[0, W], [L, W]], "Banda cercana (junto a la cámara)"),
             ("ln_medio", "x", L / 2, [[L / 2, 0], [L / 2, W]], "Línea de medio campo"),
             ("ln_gol_izq", "x", 0.0, [[0, 0], [0, W]], "Línea de gol izquierda"),
             ("ln_gol_der", "x", L, [[L, 0], [L, W]], "Línea de gol derecha")]
    if bd > 0:
        lines += [("ln_area_izq", "x", bd, [[bd, cy - bh], [bd, cy + bh]], "Frontal del área izquierda"),
                  ("ln_area_der", "x", L - bd, [[L - bd, cy - bh], [L - bd, cy + bh]], "Frontal del área derecha"),
                  ("ln_area_izq_lejos", "y", cy - bh, [[0, cy - bh], [bd, cy - bh]], "Lateral lejano del área izquierda"),
                  ("ln_area_izq_cerca", "y", cy + bh, [[0, cy + bh], [bd, cy + bh]], "Lateral cercano del área izquierda"),
                  ("ln_area_der_lejos", "y", cy - bh, [[L - bd, cy - bh], [L, cy - bh]], "Lateral lejano del área derecha"),
                  ("ln_area_der_cerca", "y", cy + bh, [[L - bd, cy + bh], [L, cy + bh]], "Lateral cercano del área derecha")]
    if gd > 0 and gh > 0:
        lines += [("ln_peq_izq", "x", gd, [[gd, cy - gh], [gd, cy + gh]], "Frontal del área pequeña izquierda"),
                  ("ln_peq_der", "x", L - gd, [[L - gd, cy - gh], [L - gd, cy + gh]], "Frontal del área pequeña derecha")]
    return dict(pitch=[L, W],
                points=[dict(id=i, x=round(x, 3), y=round(y, 3), name=nm, group=g) for i, x, y, nm, g in pts],
                lines=[dict(id=i, axis=ax, value=round(v, 3), seg=seg, name=nm) for i, ax, v, seg, nm in lines])
