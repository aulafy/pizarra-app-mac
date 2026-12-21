"""Narración en inglés al estilo de un locutor de televisión británico, con los MISMOS datos que muestra la web
(web/data/<clip>.json + ficha del partido: nombres de equipos, plantilla y nombres de jugadores).

Principios (revisados con una auditoría de Codex):
  - Fiel a los datos: solo se dice lo que se mide. Nada de goles, tiros, faltas ni silbatos (no se detectan), nada
    de "gran entrada", "superioridad" o "peligro" que el dato no demuestra.
  - Se canta cuando llega la prueba: una contra cuando el balón ya ha avanzado 30 m o ha llegado al último tercio,
    un ataque estático tras 3 s confirmado. Y se vuelve a comprobar al hablar: si el balón ya cambió de equipo,
    la frase se descarta (evita "Japan's ball now" seguido de "In the box for England!").
  - La frase se elige al decirla (no al planificar): así la variedad no se gasta en frases descartadas.
  - Emoción: 1 circulación y recuperaciones, 2 contras confirmadas y llegadas al área normales, 3 solo cuando una
    contra llega al área ("And Japan are in!"). "!" solo en nivel 3; números en letra.
  - Datos que cuentan algo: posesión en palabras ("about two thirds"), cambios de dominio en los últimos 5 minutos,
    llegadas al área y contras por parte, desenlace de los ataques largos, carreras medidas (sprint en posesión).
  - Nombres de la plantilla si los hay ("Rice finds Stones."). Sin plantilla, como mucho un puesto aproximado al
    empezar una secuencia y cambios de banda medidos ("England switch it to the left.").
  - Directo: cada frase usa solo lo ocurrido hasta ese instante (excepto la dirección de ataque y el puesto medio,
    que hoy se calculan con todo el partido).

Salida: output/<clip>/commentary_en.json  [{t, text, kind, prio, energy}]
Uso: .venv/bin/python tools/commentary.py <clip> [--seed 7]
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analytics import posesion  # noqa: E402
from analytics.webdata import load as load_webdata  # noqa: E402
from analytics.tactics import _directions  # noqa: E402

WPS = 2.7              # palabras por segundo (para planificar; la voz real fija la duración)
PAUSE_S = 0.6
BREATH_S = 1.5         # silencio mínimo antes de una frase menor (una retransmisión real apenas calla)
QUIET_S = 10.0         # tras este silencio, un dato, una frase de ambiente o una charla entre los dos
STATS_EVERY_S = 150.0
CHAT_EVERY_S = 25.0     # cada cuánto, como poco, una charla pregunta-respuesta entre narrador y comentarista
PREEMPT_PRIO = 8       # gol, tiro a puerta, contra que llega al área: interrumpen frases menores
CONFIRM_S = 2.0        # una recuperación se narra si el equipo conserva el balón este tiempo
COOLDOWN = {"story": 90, "co": 18, "seq_role": 10, "switch": 15, "recover": 12, "static": 45, "ambient": 30, "flow": 8, "chat": 25, "burst": 90, "press": 30, "gap": 120, "passes": 45}
EN_NAMES = {"inglaterra": "England", "japón": "Japan", "japon": "Japan", "españa": "Spain", "alemania": "Germany",
            "francia": "France", "italia": "Italy", "países bajos": "the Netherlands", "holanda": "Holland",
            "brasil": "Brazil", "estados unidos": "the USA", "marruecos": "Morocco", "escocia": "Scotland",
            "gales": "Wales", "irlanda": "Ireland", "bélgica": "Belgium", "suiza": "Switzerland", "croacia": "Croatia",
            "méxico": "Mexico", "corea del sur": "South Korea", "dinamarca": "Denmark", "suecia": "Sweden",
            "noruega": "Norway", "polonia": "Poland", "turquía": "Turkey", "grecia": "Greece", "egipto": "Egypt"}
NEEDS = ("s", "d", "who", "wp", "N")   # huecos que pueden faltar (jugador sin nombre ni puesto)

_U = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
      "seventeen eighteen nineteen").split()
_T = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
_ORD = {1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth", 6: "sixth", 7: "seventh", 8: "eighth",
        9: "ninth", 10: "tenth", 11: "eleventh", 12: "twelfth"}


def words(n: int) -> str:
    """Números en letra (la voz los pronuncia mejor)."""
    n = int(n)
    if n < 20:
        return _U[n]
    if n < 100:
        return _T[n // 10] + ("" if n % 10 == 0 else "-" + _U[n % 10])
    if n < 1000:
        h, r = divmod(n, 100)
        return ("a hundred" if h == 1 else f"{_U[h]} hundred") + ("" if r == 0 else " and " + words(r))
    return str(n)


def share_words(p: float) -> str | None:
    """Posesión como la diría un locutor (None si está igualada)."""
    if p < 0.55:
        return None
    if p < 0.62:
        return "a little more of the ball"
    if p < 0.7:
        return "about two thirds of the ball"
    if p < 0.78:
        return "nearly three quarters of the ball"
    return "the vast majority of the ball"


T = {
    "kickoff": ["Good evening, and welcome. {A} against {B}, and we're under way.",
                "Here we go then. {A} and {B}, and the match is under way."],
    "second_half": ["The teams have changed ends for the second half.", "And the teams have switched ends now."],
    "half_time": ["Looking back at that first half. {score}. {box}. {poss}."],
    "full_time": ["To sum up. {score}. {box}. {poss}."],
    # tiros y goles
    "goal": ["Goal! {W} have scored!", "And it's in! {W} score!", "It's a goal for {W}!"],
    "goal_score": ["{score}.", "So, {score}."],
    "shot_on": ["{who} shoots, and that's on target!", "{W} have a go, and it's on target!",
                "A strike from {W}, and it's on target!"],
    "shot_wide": ["{W} have a go, but it's wide.", "{who} shoots, just wide.", "A shot from {W}, off target."],
    # pases (circulación, nivel 1)
    "pass_nn": ["{s} finds {d}.", "{s} to {d}.", "{s}. On to {d}."],
    "pass_lat": ["{s}. Across to {d}."],
    "pass_d": ["Now {d}.", "On to {d}."],
    "pass_s": ["{s} moves it on.", "{s} plays it forward."],
    "seq_role": ["{s} has the ball now.", "The ball is with {s}."],
    "switch": ["{W} switch the play to the {side}.", "{W} move it out to the {side}.", "It goes across to the {side} for {W}."],
    "passes": ["That's {n} passes in a row for {W}.", "{W} stringing it together, {n} passes now.",
               "{n} passes on the bounce for {W}."],
    # recuperaciones (nivel 1)
    "recover": ["{W} have won it back.", "The ball is back with {W}.", "{L} have given it away.", "{W} take the ball back."],
    "recover_named": ["{wp} wins the ball back.", "{wp} takes it off {L}.", "Back with {W}, and {wp} has it."],
    # contras (nivel 2) y llegada al área tras contra (nivel 3)
    "transition": ["{W} are moving forward{fl}.", "{W} are breaking forward{fl}.", "{W} are coming forward quickly{fl}.",
                   "Now {W} are on the move{fl}."],
    "final_third": ["{W}, into the final third.", "Into the last third for {W}.", "{who} takes it into the final third.",
                    "{W} are getting closer now."],
    "trans_box": ["And {W} are into the penalty area!", "{W} are into the box on the break!",
                  "{W} have broken into the area!"],
    # llegada al área (nivel 2)
    "box": ["{W} have the ball inside the area.", "{W} are into the penalty area.", "{W} have worked it into the area."],
    # ataque estático (nivel 1)
    "static": ["{W} are keeping the ball in the {L} half.", "Patient build-up from {W} now.",
               "{W} are moving it across the {L} half."],
    "static_long": ["Still {W}. A long spell in the {L} half now.", "{W} keeping hold of it in the {L} half."],
    "outcome_lost": ["And that spell ends with {L} winning the ball back."],
    "outcome_none": ["That spell ended without {W} reaching the area."],
    # presión y espacios
    "press": ["{N} {W} players around the ball straight away.", "Instant pressure from {W}.",
              "{W} close it down straight away."],
    "gap": ["There's room between the two {L} central defenders.", "A gap between the {L} central defenders there."],
    "burst": ["A burst {fl} from {W}.", "{who} bursts away {fl}."],
    # datos
    "stat_poss": ["{P} have had {share} so far.", "{P} with {share} so far.", "So far, {P} have had {share}."],
    "stat_even": ["Possession has been fairly even so far."],
    "stat_box": ["That's {n} visits to the area for {W} now.", "{W} have been into the area {n} times."],
    "stat_trans": ["That's the {ord} break of the half from {W}.", "{W} have broken forward {n} times this half."],
    "stat_static": ["{W} have spent {m} minutes on the ball in the {L} half.",
                    "{m} minutes of patient possession for {W} in the {L} half so far."],
    "momentum": ["In the five minutes up to the {m} minute mark, {W} had more of the ball than before, and reached "
                 "the area {n} times."],
    "zone_own": ["{W} knocking it around at the back.", "{W} building from deep."],
    "zone_mid": ["{W} moving it through midfield.", "{W} in possession in midfield."],
    "zone_att": ["{W} high up the pitch now.", "{W} in the final third."],
    # jugada continua (narrador): sale del movimiento del balón y de quién lo lleva
    "flow_long": ["Long ball forward from {W}.", "{W} go long.", "Hit long by {W}{fl}."],
    "flow_keeper": ["Back to the keeper.", "{W} go back to their keeper.", "All the way back to the {W} keeper."],
    "flow_recycle": ["{W} recycle it, back into midfield.", "Patient from {W}, back it goes.", "{W} turn it back and start again."],
    "flow_carry": ["{who} carries it forward.", "{who} drives on.", "{who} running with it."],
    "flow_keep": ["{W} keep it moving.", "Neat and tidy from {W}.", "{W} knock it about."],
    # charlas: el narrador pregunta o comenta, el comentarista responde con el dato
    "chat_poss_q": ["{P} seeing a lot of the ball, aren't they?", "Plenty of possession for {P} again.",
                    "It's mostly {P} on the ball, isn't it?"],
    "chat_poss_a": ["They are. {share} so far, and {L} have spent most of it without the ball.",
                    "{share} for {P}. {L} have had to be patient.", "No doubt. {share} so far for {P}."],
    "chat_shape_q": ["{W} look very compact without the ball.", "{W} are keeping it tight at the back, aren't they?"],
    "chat_shape_a": ["Very much so. About {d} metres from front to back when they haven't got it.",
                     "They are. {d} metres between their lines, there's not much space to play through."],
    "chat_terr_q": ["{W} have pinned {L} back lately.", "{L} can't get out at the moment."],
    "chat_terr_a": ["They have. {p} percent of the last five minutes in the final third.",
                    "{p} percent of the last five minutes spent in the final third by {W}."],
    "chat_press_q": ["{W} win it back quickly when they lose it.", "{W} don't give anyone time on the ball."],
    "chat_press_a": ["{n} times this half they've pressed straight away after losing it.",
                     "That's {n} times this half, straight back at them as soon as it's gone."],
    "chat_shots_q": ["Lots of the ball for {W}, but what about the end product?", "{W} need to make it count, don't they?"],
    "chat_shots_a": ["{n} shots so far, only {m} on target.", "{n} attempts, {m} on target. Not enough to worry the keeper yet."],
    "chat_break_q": ["{L} look exposed when they lose it.", "{W} are dangerous on the break."],
    "chat_break_a": ["{n} times this half {W} have broken on them.", "That's {n} breaks this half for {W}."],
    "chat_pass_q": ["{W} are keeping the ball nicely.", "Good circulation from {W}."],
    "chat_pass_a": ["{n} passes this half, to {m} for {L}.", "{n} passes for {W} this half. {L} have managed {m}."],
    "chat_box_q": ["{W} are getting into the area a lot.", "{W} keep finding a way into the box."],
    "chat_box_a": ["{n} times now. The final ball just hasn't come.", "{n} visits to the area, and still nothing to show for it."],
    "chat_box_a_scored": ["{n} times now, and they've already scored from it.", "{n} visits to the area. They've made one count."],
    # ---- comentarista (segunda voz): análisis con datos medidos, tono de conversación ----
    "co_shots": ["{W} have had {n} shots now, but only {m} on target.",
                 "That's {n} attempts from {W}, and just {m} of them on target.",
                 "{n} shots for {W}. They'll want more of those to test the keeper, only {m} on target."],
    "co_shots_good": ["{W} are making their chances count. {m} of their {n} shots on target."],
    "co_goal_context": ["And that's come against the run of play. {L} had {share} before that.",
                        "{L} have had {share}, and they're the ones behind."],
    "co_goal_lead": ["{W} have been the better side, and now they've got the goal to show for it."],
    "co_break_against": ["That's the {ord} time {L} have been caught on the break this half.",
                         "{L} keep getting caught on the counter. That's {n} times this half."],
    "co_press": ["{W} are pressing straight away when they lose it. That's {n} times this half.",
                 "Look at {W} hunting the ball as soon as it's gone. {n} times in this half already."],
    "co_static": ["{W} have had {n} long spells in the {L} half, and only {m} of them have reached the area.",
                  "Plenty of the ball for {W} in the {L} half, but {L} are dealing with it. {m} of {n} spells reached the area."],
    "co_compact": ["{W} are very compact out of possession, about {d} metres from back to front.",
                   "When {W} haven't got the ball, they squeeze right up. Only {d} metres from front to back."],
    "co_stretched": ["{W} are quite stretched out of possession, about {d} metres between the lines.",
                     "There's a lot of space between {W}'s lines, about {d} metres."],
    "co_wide": ["{W} are stretching the pitch when they've got it, about {w} metres wide."],
    "co_territory": ["In the last five minutes, {W} have had the ball in the final third {p} percent of the time.",
                     "{W} have pinned {L} back. {p} percent of the last five minutes in the final third."],
    "co_passes": ["{W} have strung together {n} passes this half, {L} {m}.",
                  "Pass count this half: {W} {n}, {L} {m}. You can see who's controlling it."],
    # ---- contexto del partido (si el usuario lo ha dado; ver analytics/context.py) ----
    "ctx_intro": ["{competition_round}. {stakes}", "This is {competition_round}. {stakes}"],
    "ctx_table": ["{A} come into this {posA} in the table on {ptsA} points. {B} are {posB}, with {ptsB}.",
                  "A look at the table: {A} {posA} on {ptsA} points, {B} {posB} on {ptsB}."],
    "ctx_form": ["{W} have had {form} coming into this one.", "Coming into this, {W} have had {form}."],
    "ctx_streak": ["{W} arrive on a run of {streak}."],
    "ctx_h2h": ["Head to head, {A} have won {a}, {B} {b}, and there have been {d} draws.",
                "Between these two: {a} wins for {A}, {b} for {B}, {d} draws."],
    "ctx_h2h_last": ["The last time they met, {last}"],
    "ctx_note": ["{note}"],
    "ctx_team_note": ["A word on {W}. {note}"],
    "ctx_player": ["{name} there. {note}"],
    "ctx_goal_table": ["If it stays like this, {W} would move on to {pts} points."],
    "ctx_ft_table": ["That result takes {W} to {pts} points.", "{W} move on to {pts} points with that result."],
    # ---- hilos narrativos: la historia del partido, con datos ----
    "story_contrast": ["{L} have had {share}, but it's {W} who lead.", "All that possession for {L}, {share}, and yet {W} are in front.",
                       "{W} ahead, even though {L} have had {share}."],
    "story_time": ["{when}, and {score}.", "{when}. {score}."],
    "story_chasing": ["{L} still looking for a way back.", "{L} need a goal from somewhere.", "Time is running out for {L}."],
    "story_pressure": ["That's {n} visits to the area in five minutes for {W}. The pressure is building.",
                       "{W} keep knocking on the door. {n} times into the area in the last five minutes."],
    "story_flank": ["{W} keep coming down the {side}. That's where they're finding space.",
                    "Again down the {side} for {W}. It's become a pattern."],
    "story_response": ["{L} looking for an immediate response.", "Now we'll see how {L} react."],
    "story_flat": ["It's gone a bit flat. Nobody has got into the area for {m} minutes.",
                   "A quiet spell. {m} minutes now without anyone reaching the area."],
    "story_halves": ["In the first half it was {A} {bA} visits to the area, {B} {bB}. Let's see if that changes."],
    "co_gap": ["That gap between the {L} centre-backs keeps appearing. It's the {ord} time this half."],
}


# Intensidad base de cada tipo de frase (0 = calma, 1 = gol). Se suma la cercanía del balón a la portería rival.
INTENSITY = {"goal": 1.0, "trans_box": 0.9, "shot_on": 0.85, "shot_wide": 0.75, "box": 0.7, "final_third": 0.6,
             "burst": 0.6, "transition": 0.55, "goal_score": 0.5, "press": 0.45, "recover": 0.35, "recover_named": 0.35,
             "switch": 0.3, "flow_long": 0.45, "flow_carry": 0.4, "flow_keeper": 0.15, "flow_recycle": 0.2, "flow_keep": 0.25, "static": 0.25, "static_long": 0.2, "seq_role": 0.2, "passes": 0.3, "gap": 0.25}


def level_of(i: float) -> int:
    """Intensidad 0-1 → nivel de interpretación 1-5 (la voz y, si lo hay, el público siguen este nivel)."""
    for lv, th in ((1, 0.2), (2, 0.4), (3, 0.6), (4, 0.84)):
        if i < th:
            return lv
    return 5                                             # solo tiros, goles y contras que llegan al área


CLUB_AFFIX = re.compile(r"^(?:(?:CD|UD|CF|FC|SD|AD|RCD|RC|SC|CE|UE|CA|AC|AS|SS|US|SV|VfB|VfL|TSG|AFC|CP|SL|SAD)\.?\s+)+|"
                        r"(?:\s+(?:CF|FC|CD|SD|AD|SAD|B|C|D|II|III|Sub-?\d+))+$")


def short_club(name: str) -> str:
    """Nombre corto de club para la voz: quita siglas (CD, UD, FC…) y filiales (B, C). Las selecciones quedan igual."""
    s = CLUB_AFFIX.sub("", name or "").strip()
    return s or name


class Picker:
    """Elige una plantilla sin repetir las últimas de cada tipo (y que no necesite un jugador que falta)."""
    def __init__(self, seed: int):
        self.rng = random.Random(seed); self.last: dict[str, list[int]] = {}

    def __call__(self, kind: str, **kw) -> str | None:
        opts = T[kind]; recent = self.last.setdefault(kind, [])
        usable = [i for i, o in enumerate(opts) if all(("{" + k + "}") not in o or kw.get(k) for k in NEEDS)]
        if not usable:
            return None
        ok = [i for i in usable if i not in recent] or usable
        i = self.rng.choice(ok); recent.append(i); del recent[:-max(1, len(opts) // 2)]
        s = opts[i].format(**kw)
        return re.sub(r"(^|[.!?]\s+)([a-z])", lambda m_: m_.group(1) + m_.group(2).upper(), s)   # mayúscula tras punto


def dur_of(text: str) -> float:
    return len(text.split()) / WPS + PAUSE_S


def load(clip: str):
    d = load_webdata(clip, ROOT)
    matches = json.loads((ROOT / "web" / "data" / "matches.json").read_text())
    match = next((m for m in (matches if isinstance(matches, list) else matches.get("matches", [])) if m.get("id") == clip), {})
    return d, match


def arr(v):
    return np.array([np.nan if x is None else x for x in v], float)


def directions(d: dict) -> np.ndarray:
    """Dirección de ataque por fotograma (la misma regla del análisis), desde las pistas de la web."""
    n, fps = d["meta"]["frames"], d["meta"]["fps"]
    rows = []
    for t in d["tracks"]:
        if t["role"] not in ("player", "goalkeeper") or t["team"] not in ("A", "B"):
            continue
        x = arr(t["x"]); est = np.zeros(len(x), bool)
        for a, b in t.get("est", []):
            est[max(0, a - t["f0"]):b - t["f0"] + 1] = True
        k = np.nonzero(~est & ~np.isnan(x))[0][::3]
        rows.append(pd.DataFrame({"frame": t["f0"] + k, "x": x[k], "team_label": t["team"], "role": t["role"]}))
    from analytics import partes
    partes.poner(d["meta"])
    return _directions(pd.concat(rows, ignore_index=True), n, fps)


def role_names(d: dict, dirs: np.ndarray, fps: float) -> list:
    """Puesto aproximado por la posición media normalizada a la dirección de ataque. Solo para tramos seguidos al
    menos 10 s. Atacando hacia +x, la izquierda del equipo es la banda de y pequeña (la y crece hacia la cámara)."""
    out = []
    for t in d["tracks"]:
        if t["team"] not in ("A", "B") or t["role"] not in ("player", "goalkeeper"):
            out.append(None); continue
        if t["role"] == "goalkeeper":
            out.append("the keeper"); continue
        x, y = arr(t["x"]), arr(t["y"])
        if np.sum(~np.isnan(x)) < 10 * fps:
            out.append(None); continue
        f = t["f0"] + np.arange(len(x)); k = 0 if t["team"] == "A" else 1
        fwd = dirs[np.minimum(f, len(dirs) - 1), k] > 0
        a, s = np.nanmedian(np.where(fwd, x, 105 - x)), np.nanmedian(np.where(fwd, y, 68 - y))
        lat = "left" if s < 22 else "right" if s > 46 else "centre"
        if a < 33:
            out.append({"left": "the left-back", "right": "the right-back", "centre": "the centre-half"}[lat])
        elif a < 62:
            out.append({"left": "the left midfielder", "right": "the right midfielder", "centre": "the midfielder"}[lat])
        else:
            out.append({"left": "the left winger", "right": "the right winger", "centre": "the striker"}[lat])
    return out


def build(clip: str, seed: int = 7) -> list[dict]:
    d, match = load(clip)
    fps, n = d["meta"]["fps"], d["meta"]["frames"]
    tracks = d["tracks"]
    team = {k: (match.get("teams", {}).get(k, {}).get("name") or ("the home side" if k == "A" else "the visitors")) for k in "AB"}
    team = {k: EN_NAMES.get(v.lower(), v) for k, v in team.items()}
    team = {k: short_club(v) for k, v in team.items()}    # "UD Las Palmas C" → "Las Palmas", como lo diría un locutor
    names = match.get("players", {})
    from analytics.context import normalize as ctx_norm, form_words, streak_words
    ctx = ctx_norm(match.get("context"))
    dirs = directions(d)
    from analytics.profile import from_meta as _pm
    L_PITCH = _pm(d.get("meta")).length
    roles = role_names(d, dirs, fps)
    other = {"A": "B", "B": "A"}
    K = {"A": 0, "B": 1}
    pick = Picker(seed)
    sec = lambda s: int(s * fps)  # noqa: E731

    def name_of(i):
        """Nombre de la plantilla ("10 · Javi" → "Javi"); con solo el dorsal leído ("10") → "number ten"."""
        nm = names.get(tracks[i]["label"]) if i is not None and 0 <= i < len(tracks) else None
        if not nm:
            return None
        nm = nm.split("·")[-1].strip()
        return f"number {words(int(nm))}" if nm.isdigit() else nm

    def who_t(i, k, allow_keeper=False):
        """Para una jugada del equipo k: el nombre, o "England's left winger"; nunca de otro equipo."""
        if i is None or not (0 <= i < len(tracks)) or tracks[i]["team"] != k:
            return None
        nm = name_of(i)
        if nm:
            return f"{team[k]}'s {nm}" if nm.startswith("number ") else nm
        r = roles[i]
        if not r or (r == "the keeper" and not allow_keeper):
            return None
        return f"the {team[k]} {r[4:]}"                  # sin posesivo: "England's" se entendía mal

    def score_words(g):
        a, b = g["A"], g["B"]
        if a == b:
            return "It's goalless" if a == 0 else f"It's {words(a)} all"
        lead, lag = ("A", "B") if a > b else ("B", "A")
        return f"{team[lead]} lead {words(max(a, b))}-{'nil' if min(a, b) == 0 else words(min(a, b))}"

    def score_at(f1):
        g = {"A": 0, "B": 0}
        for sh in d.get("shots", []):
            if sh["outcome"] == "gol" and sh["end"] < f1:
                g[sh["team"]] += 1
        return g

    poss_idx = np.array(d["possession"], int)
    tr_team = np.array([K.get(t["team"], -1) for t in tracks])
    poss_team = np.where(poss_idx >= 0, tr_team[np.clip(poss_idx, 0, None)], -1)    # 0 A, 1 B, -1 nadie
    ball = d["ball"]
    bx = np.array([np.nan if (not b or b[2] is None) else b[2] for b in ball], float)
    by = np.array([np.nan if (not b or b[3] is None) else b[3] for b in ball], float)

    def adv(k, f):
        fwd = dirs[np.minimum(f, n - 1), K[k]] > 0
        return np.where(fwd, bx[f], 105 - bx[f])

    def side_of(k, f):
        """'left'/'right' según hacia dónde ataca k, o None si el balón va por el centro."""
        if not (0 <= f < n) or np.isnan(by[f]) or abs(by[f] - 34) < 12:
            return None
        fwd = dirs[min(f, n - 1), K[k]] > 0
        return "left" if ((by[f] < 34) == fwd) else "right"

    def fl(k, f):
        s = side_of(k, f)
        return f" down the {s}" if s else ""

    def holder(f):
        i = int(poss_idx[f]) if 0 <= f < n else -1
        return i if i >= 0 else None

    def in_control(k, f, window_s=1.0):
        """¿Tiene k el balón ahora? (mayoría de los fotogramas con dueño del último segundo)."""
        w = poss_team[max(0, f - sec(window_s)):f + 1]
        w = w[w >= 0]
        return len(w) > 0 and (w == K[k]).mean() >= 0.6

    # ---------- candidatos ----------
    cands = []
    def add(f, prio, kind, kw, stale=3.0, energy=1, check=None, speaker="lead"):
        cands.append(dict(f=int(f), prio=prio, kind=kind, kw=kw, stale=stale, energy=energy, check=check,
                          speaker=speaker))

    add(sec(1), 9, "kickoff", dict(A=team["A"], B=team["B"]), 10, 1)
    sw = np.nonzero(np.diff(dirs[:, 0]))[0]
    half = int(sw[0]) + 1 if len(sw) else None
    if half:
        add(half, 9, "half_time", dict(upto=half), 30, 1)
        add(half + sec(6), 9, "second_half", {}, 30, 1)
    add(n - sec(16), 9, "full_time", dict(upto=n - sec(16)), 30, 1)

    # pases: nombres si los hay; si no, un puesto al empezar la secuencia y cambios de banda medidos
    seq_team, seq_t, seq_roles, run, last_mile = None, -1e9, 0, 0, -1e9

    def pos(i, f):
        t = tracks[i]; j = f - t["f0"]
        if 0 <= j < len(t["x"]) and t["x"][j] is not None:
            return t["x"][j], t["y"][j]
        return None
    for e in d["events"]:
        if e["type"] != "pass":
            seq_team, run = None, 0
            continue
        k, f = e["team"], e["frame"]
        new_seq = k != seq_team or e["t"] - seq_t > 8     # la racha se corta con el rival o 8 s sin pase
        if new_seq:
            seq_team, seq_roles, run = k, 0, 0
        seq_t = e["t"]; run += 1
        sn, dn = name_of(e["src"]), name_of(e["dst"])
        if sn and dn and sn != dn:
            ps, pd_ = pos(e["src"], f), pos(e["dst"], f)
            lat = bool(ps and pd_ and abs(pd_[1] - ps[1]) >= 8 and abs(pd_[0] - ps[0]) <= 4)
            add(f, 2, "pass_lat" if lat else "pass_nn", dict(s=sn, d=dn), 1.2, 1, check=k)
        elif dn:
            add(f, 2, "pass_d", dict(d=dn), 1.2, 1, check=k)
        elif sn:
            add(f, 2, "pass_s", dict(s=sn), 1.2, 1, check=k)
        else:
            if new_seq and seq_roles == 0:
                r = who_t(e["src"], k, allow_keeper=True)
                if r:
                    add(f, 2, "seq_role", dict(s=r), 1.2, 1, check=k); seq_roles = 1
            f2 = min(n - 1, f + sec(2.5))                  # cambio de banda medido
            s1, s2 = side_of(k, f), side_of(k, f2)
            w = poss_team[f:f2 + 1]; w = w[w >= 0]
            if s1 and s2 and s1 != s2 and len(w) and (w == K[k]).mean() >= 0.9:
                add(f2, 3, "switch", dict(W=team[k], side=s2), 1.5, 1, check=k)
        if run in (10, 20) and e["t"] - last_mile >= COOLDOWN["passes"]:
            add(f, 4, "passes", dict(n=words(run), W=team[k]), 3.0, 1, check=k); last_mile = e["t"]

    # recuperaciones confirmadas (si no las cuenta ya la contra que sigue)
    conf = sec(CONFIRM_S)
    trans = [p for p in d["phases"] if p["type"] == "transicion_ofensiva"]
    trans_starts = np.array(sorted(p["start"] for p in trans))
    for e in d["events"]:
        if e["type"] != "turnover":
            continue
        L = e["team"]; W = other[L]; f = e["frame"]
        if (poss_team[f:f + conf] == K[W]).mean() < 0.75:
            continue
        k = np.searchsorted(trans_starts, f - fps)
        if k < len(trans_starts) and trans_starts[k] <= f + 2 * fps:
            continue
        wp = name_of(e["dst"])
        add(f + conf, 3, "recover_named" if wp else "recover", dict(wp=wp, W=team[W], L=team[L]), 1.5, 1, check=W)

    # contras: se cantan cuando el balón ya ha avanzado 30 m o ha llegado al último tercio (la prueba)
    boxes = [p for p in d["phases"] if p["type"] == "llegada_area"]
    # jugada continua: pase largo, balón atrás al portero, reinicio, conducción (del balón y de quién lo lleva)
    ksec = sec(1)
    holder_arr = poss_idx
    for k in "AB":
        own = poss_team == K[k]
        idx_own = np.nonzero(own & ~np.isnan(bx))[0]
        if len(idx_own) < 10:
            continue
        a_all = np.full(n, np.nan); a_all[idx_own] = adv(k, idx_own)
        last = {"long": -10**9, "rec": -10**9, "carry": -10**9, "keep": -10**9}
        for f_ in idx_own[::5]:
            w0 = f_ - 2 * ksec
            if w0 < 0 or not own[w0:f_ + 1].all():
                continue
            back = a_all[w0:f_ + 1]
            if np.isnan(back).all():
                continue
            gain = a_all[f_] - np.nanmin(back)
            if gain >= 22 * L_PITCH / 105 and f_ - last["long"] > sec(15):
                add(f_, 3, "flow_long", dict(W=team[k], fl=fl(k, f_)), 1.5, 1, check=k); last["long"] = f_
                continue
            w3 = f_ - 3 * ksec
            if w3 >= 0 and own[w3:f_ + 1].all() and not np.isnan(a_all[w3]):
                drop = a_all[w3] - a_all[f_]
                h_ = holder(f_)
                if drop >= 15 * L_PITCH / 105 and f_ - last["rec"] > sec(20):
                    kind = "flow_keeper" if h_ is not None and tracks[h_]["role"] == "goalkeeper" else "flow_recycle"
                    add(f_, 2, kind, dict(W=team[k]), 1.5, 1, check=k); last["rec"] = f_
                    continue
                if h_ is not None and (holder_arr[w3:f_ + 1] == h_).mean() > 0.8 and a_all[f_] - a_all[w3] >= 8 \
                        and f_ - last["carry"] > sec(15):
                    w_ = who_t(h_, k)
                    if w_:
                        add(f_, 3, "flow_carry", dict(who=w_), 1.5, 1, check=k); last["carry"] = f_
                        continue
            if f_ - last["keep"] > sec(25) and own[max(0, f_ - sec(8)):f_ + 1].mean() > 0.9:
                add(f_, 1, "flow_keep", dict(W=team[k]), 2.0, 1, check=k); last["keep"] = f_

    # entrada en el último tercio con el balón (venía de lejos en la misma posesión): encadena la jugada
    for k in "AB":
        own = poss_team == K[k]
        a_all = np.full(n, np.nan)
        idx_own = np.nonzero(own & ~np.isnan(bx))[0]
        if len(idx_own):
            a_all[idx_own] = adv(k, idx_own)
        third = L_PITCH * 2 / 3
        last_fire = -10**9
        for f_ in idx_own[1:]:
            if a_all[f_] >= third and f_ - last_fire > sec(20):
                back = a_all[max(0, f_ - sec(4)):f_]
                if np.nanmin(back) < L_PITCH * 0.55 and own[max(0, f_ - sec(4)):f_].mean() > 0.8:
                    add(f_, 5, "final_third", dict(W=team[k], who=who_t(holder(f_), k)), 2.0, 2, check=k)
                    last_fire = f_
    for p in trans:
        W = p["team"]
        fs = np.arange(p["start"], min(n, p["start"] + sec(10) + 1))
        a = adv(W, fs); ok = ~np.isnan(a)
        if not ok.any():
            continue
        a0 = a[ok][0]
        hit = np.nonzero(ok & ((a >= 70) | (a - a0 >= 30)))[0]
        f_known = int(fs[hit[0]]) if len(hit) else int(p["end"])
        box_in = next((b["start"] for b in boxes if b["team"] == W and p["start"] <= b["start"] <= p["end"] + sec(1)), None)
        if box_in is not None and box_in <= f_known + sec(1.5):
            continue                                       # llega al área enseguida: basta con "And Japan are in!"
        add(f_known, 7, "transition", dict(W=team[W], fl=fl(W, f_known), who=who_t(holder(f_known), W)), 2.5, 2, check=W)
    for b in boxes:
        W = b["team"]
        in_trans = any(q["team"] == W and q["start"] <= b["start"] <= q["end"] + sec(1) for q in trans)
        who = who_t(holder(b["start"]), W)
        if in_trans:
            add(b["start"], 8, "trans_box", dict(W=team[W], who=who), 2.0, 3, check=W)
        else:
            add(b["start"], 6, "box", dict(W=team[W], who=who), 2.0, 2, check=W)

    # ataque estático: confirmado tras 3 s; si es largo, otra frase; y su desenlace si acaba en pérdida
    for p in d["phases"]:
        if p["type"] != "ataque_estatico":
            continue
        W, L = p["team"], other[p["team"]]
        add(p["start"] + sec(3), 5, "static", dict(W=team[W], L=team[L]), 4.0, 1, check=W)
        if p["dur"] >= 25:
            add(p["start"] + sec(20), 4, "static_long", dict(W=team[W], L=team[L]), 5.0, 1, check=W)
        if p["dur"] >= 15 and p["outcome"] == "perdida":
            add(p["end"] + conf, 4, "outcome_lost", dict(L=team[L]), 3.0, 1, check=L)
        elif p["dur"] >= 15 and p["outcome"] == "sin_llegada":
            add(p["end"] + sec(1), 4, "outcome_none", dict(W=team[W]), 4.0, 1)

    for m in d["moments"]:
        if m["type"] == "presion_inmediata" and m.get("score", 0) >= 1.0:
            nplay = len(m.get("players", []))
            add(m["start"] + sec(min(2.0, m["dur"])), 4, "press",
                dict(W=team[m["team"]], N=words(nplay).capitalize() if 3 <= nplay <= 5 else None), 2.0, 1)
        elif m["type"] == "hueco_centrales" and m.get("score", 0) >= 1.0:
            add(m["start"], 3, "gap", dict(L=team[m["team"]]), 2.0, 1)

    # carreras medidas: sprint (≥ 25,2 km/h ≥ 1 s) con el balón y ≥ 10 m hacia delante
    for i, t in enumerate(tracks):
        if t["team"] not in ("A", "B") or t["role"] != "player":
            continue
        x = arr(t["x"])
        for e_ in t.get("sprints", []):
            j1, j0 = e_ - t["f0"], e_ - t["f0"] - sec(2)
            if j0 < 0 or j1 >= len(x) or np.isnan(x[j0]) or np.isnan(x[j1]):
                continue
            if (poss_idx[max(0, e_ - sec(1.5)):e_ + 1] == i).mean() < 0.5:
                continue
            fwd = dirs[min(e_, n - 1), K[t["team"]]] > 0
            if (x[j1] - x[j0]) * (1 if fwd else -1) < 10:
                continue
            s = side_of(t["team"], e_)
            add(e_, 5, "burst", dict(W=team[t["team"]], fl=f"down the {s}" if s else "through the middle",
                                     who=name_of(i)), 2.0, 2, check=t["team"])
    # tiros: se dicen cuando se sabe el resultado (el balón llega a la línea); el gol, con el marcador
    goals_so_far = {"A": 0, "B": 0}
    for sh in d.get("shots", []):
        W = sh["team"]
        if sh["outcome"] == "gol":
            goals_so_far[W] += 1
            add(sh["end"], 10, "goal", dict(W=team[W]), 4.0, 3)
            add(sh["end"] + sec(6), 9, "goal_score", dict(score=score_words(dict(goals_so_far))), 15.0, 2)
        elif sh["outcome"] == "a_puerta":
            add(sh["end"], 8, "shot_on", dict(W=team[W], who=who_t(holder(sh["frame"]), W)), 2.0, 3)
        else:
            add(sh["end"], 6, "shot_wide", dict(W=team[W], who=who_t(holder(sh["frame"]), W)), 2.0, 2)
    # ---------- comentarista: análisis medido, como réplica a una jugada o en los ratos tranquilos ----------
    def half_start(f):
        return half if (half and f >= half) else 0

    def per_half(items, k, f, key="start"):
        """Cuántos items del equipo k hay en la parte actual hasta f (incluido)."""
        h0 = half_start(f)
        return sum(1 for it in items if it["team"] == k and h0 <= it[key] <= f)

    shots_l = d.get("shots", [])
    for sh in shots_l:                                   # conversión de tiros
        if sh["outcome"] == "gol":
            continue
        W = sh["team"]
        mine = [x for x in shots_l if x["team"] == W and x["end"] <= sh["end"]]
        n_, m_ = len(mine), sum(x["outcome"] != "fuera" for x in mine)
        if n_ >= 4 and n_ % 3 == 1:
            kind = "co_shots_good" if m_ / n_ >= 0.6 else "co_shots"
            add(sh["end"] + sec(5), 4, kind, dict(W=team[W], n=words(n_), m=words(m_)), 12, 1, speaker="co")
    cumA_ = np.cumsum(poss_team == 0); cumB_ = np.cumsum(poss_team == 1)
    for sh in shots_l:                                   # contexto del gol
        if sh["outcome"] != "gol":
            continue
        W, L = sh["team"], other[sh["team"]]
        f1 = sh["frame"]; a_, b_ = cumA_[f1], cumB_[f1]
        if a_ + b_ < 300 * fps:
            continue
        shareL = (a_ if L == "A" else b_) / (a_ + b_)
        if shareL >= 0.58:
            add(sh["end"] + sec(20), 5, "co_goal_context", dict(L=team[L], share=share_words(shareL) or "a lot of the ball"),
                30, 1, speaker="co")
        elif 1 - shareL >= 0.55:
            add(sh["end"] + sec(20), 5, "co_goal_lead", dict(W=team[W]), 30, 1, speaker="co")
    for p in trans:                                      # contras recibidas
        L = other[p["team"]]
        nb = sum(1 for q in trans if q["team"] == p["team"] and half_start(p["start"]) <= q["start"] <= p["start"])
        if nb in (3, 6, 10, 15):
            add(p["end"] + sec(6), 3, "co_break_against", dict(L=team[L], n=words(nb), ord=_ORD.get(nb, words(nb))), 12, 1,
                speaker="co")
    press_m = [m for m in d["moments"] if m["type"] == "presion_inmediata"]
    for m in press_m:
        nb = per_half(press_m, m["team"], m["start"])
        if nb in (3, 10, 20):                            # como mucho tres veces por parte y equipo
            add(m["end"] + sec(4), 3, "co_press", dict(W=team[m["team"]], n=words(nb)), 12, 1, speaker="co")
    statics = [p for p in d["phases"] if p["type"] == "ataque_estatico"]
    for p in statics:
        W, L = p["team"], other[p["team"]]
        mine = [q for q in statics if q["team"] == W and half_start(p["start"]) <= q["start"] <= p["start"]]
        if len(mine) >= 3 and len(mine) % 3 == 0:
            add(p["end"] + sec(4), 3, "co_static", dict(W=team[W], L=team[L], n=words(len(mine)),
                                                         m=words(sum(q["outcome"] == "area" for q in mine))), 15, 1, speaker="co")
    gaps = [m for m in d["moments"] if m["type"] == "hueco_centrales"]
    for m in gaps:
        nb = per_half(gaps, m["team"], m["start"])
        if nb >= 3 and nb % 3 == 0:
            add(m["start"] + sec(5), 3, "co_gap", dict(L=team[m["team"]], ord=_ORD.get(nb, words(nb))), 12, 1, speaker="co")

    # análisis periódico (forma, anchura, territorio, pases), cada ~75 s, esperando un rato tranquilo
    shape = d.get("shape") or []
    wid = {k: np.full(n, np.nan) for k in "AB"}; dep = {k: np.full(n, np.nan) for k in "AB"}
    for f_, sv in enumerate(shape[:n]):
        for k_ in "AB":
            if sv and k_ in sv and sv[k_]:
                wid[k_][f_], dep[k_][f_] = sv[k_][0], sv[k_][1]
    passes = [e for e in d["events"] if e["type"] == "pass"]
    rot = ["co_shape", "co_territory", "co_passes", "co_wide"]
    for j, f_ in enumerate(range(sec(150), n - sec(30), sec(75))):
        kind = rot[j % len(rot)]
        w0 = max(0, f_ - sec(120))
        if kind == "co_shape":                           # forma sin balón, últimos 2 min
            best = None
            for k_ in "AB":
                mask = poss_team[w0:f_] == (1 - K[k_])
                dd = dep[k_][w0:f_][mask]
                dd = dd[~np.isnan(dd)]
                if len(dd) >= 30 * fps:
                    med = float(np.median(dd))
                    if 18 <= med <= 27 or 40 <= med <= 55:      # fuera de ahí, la cámara no ve a todo el equipo
                        best = best or (k_, med)
            if best:
                k_, med = best
                add(f_, 3, "co_compact" if med <= 27 else "co_stretched", dict(W=team[k_], d=words(round(med))), 30, 1,
                    speaker="co")
        elif kind == "co_wide":
            for k_ in "AB":
                mask = poss_team[w0:f_] == K[k_]
                ww = wid[k_][w0:f_][mask]; ww = ww[~np.isnan(ww)]
                if len(ww) >= 30 * fps and np.median(ww) >= 45:
                    add(f_, 3, "co_wide", dict(W=team[k_], w=words(round(float(np.median(ww))))), 30, 1, speaker="co")
                    break
        elif kind == "co_territory":                     # balón en el último tercio, últimos 5 min
            w5 = max(0, f_ - sec(300))
            if np.isin(poss_team[w5:f_], [K["A"], K["B"]]).mean() < 0.5:     # sin saber quién la tiene, no hay «dominio»
                continue
            for k_ in "AB":
                own = poss_team[w5:f_] == K[k_]
                fs_ = np.arange(w5, f_)[own]
                if len(fs_) < 60 * fps:
                    continue
                a_ = adv(k_, fs_); a_ = a_[~np.isnan(a_)]
                share = float((a_ >= 70).mean()) if len(a_) else 0
                if share >= 0.3:
                    add(f_, 3, "co_territory", dict(W=team[k_], L=team[other[k_]], p=words(int(round(100 * share, -1)))),
                        30, 1, speaker="co")
                    break
        elif kind == "co_passes":
            h0 = half_start(f_)
            cA = sum(1 for e in passes if e["team"] == "A" and h0 <= e["frame"] <= f_)
            cB = sum(1 for e in passes if e["team"] == "B" and h0 <= e["frame"] <= f_)
            if max(cA, cB) >= 15 and max(cA, cB) >= 1.5 * max(1, min(cA, cB)):
                k_ = "A" if cA >= cB else "B"
                add(f_, 3, "co_passes", dict(W=team[k_], L=team[other[k_]], n=words(max(cA, cB)), m=words(min(cA, cB))),
                    30, 1, speaker="co")
    # ---------- hilos narrativos (la historia del partido, siempre con lo ya ocurrido) ----------
    def minute_at(f):
        """Minuto de partido (el vídeo empieza en el saque; la segunda parte cuenta desde 45)."""
        if half and f >= half:
            return 45 + (f - half) / fps / 60
        return f / fps / 60

    def score_now(f):
        g = score_at(f)
        return g, score_words(g)

    def frame_at_minute(mn):
        if half and mn >= 45:
            return half + int((mn - 45) * 60 * fps)
        return int(mn * 60 * fps)

    goals_l = [sh for sh in shots_l if sh["outcome"] == "gol"]
    # 1) marcas de tiempo con el marcador (y quién persigue el partido)
    WHEN = {30: "Half an hour gone", 60: "An hour played", 75: "Fifteen minutes to go", 85: "Five minutes left"}
    for mn, txt in WHEN.items():
        f_ = frame_at_minute(mn)
        if 0 < f_ < n - sec(30) and (mn < 45 or half):
            g_, sw_ = score_now(f_)
            add(f_, 4, "story_time", dict(when=txt, score=sw_), 40, 1)
            if mn >= 60 and g_["A"] != g_["B"]:
                L_ = "A" if g_["A"] < g_["B"] else "B"
                add(f_ + sec(8), 3, "story_chasing", dict(L=team[L_]), 40, 1, speaker="co")
    # 2) tras un gol: el que va perdiendo busca respuesta; y el contraste posesión-marcador, cada ~10 min
    for sh in goals_l:
        g_ = score_at(sh["end"] + 1)
        if g_["A"] != g_["B"]:
            L_ = "A" if g_["A"] < g_["B"] else "B"
            add(sh["end"] + sec(70), 3, "story_response", dict(L=team[L_]), 60, 1)
    for f_ in range(sec(300), n - sec(60), sec(1200)):    # el contraste, cada ~20 min
        g_ = score_at(f_)
        if g_["A"] == g_["B"]:
            continue
        W_ = "A" if g_["A"] > g_["B"] else "B"; L_ = other[W_]
        a_, b_ = int(cumA_[f_]), int(cumB_[f_])          # posesión acumulada hasta ese momento
        shL = (a_ if L_ == "A" else b_) / max(1, a_ + b_)
        if shL >= 0.55 and not posesion.dudosa(d["meta"], match):
            add(f_, 3, "story_contrast", dict(W=team[W_], L=team[L_], share=share_words(shL) or "more of the ball"), 120, 1,
                speaker="co")
    # 3) presión que crece: 3+ llegadas al área de un equipo en 5 minutos
    last_p = {"A": -10**9, "B": -10**9}
    for b in boxes:
        k_ = b["team"]
        recent = [x for x in boxes if x["team"] == k_ and b["start"] - sec(300) <= x["start"] <= b["start"]]
        if len(recent) >= 3 and b["start"] - last_p[k_] > sec(900):     # como mucho una vez cada 15 min por equipo
            add(b["start"] + sec(6), 4, "story_pressure", dict(W=team[k_], n=words(len(recent))), 15, 1, speaker="co")
            last_p[k_] = b["start"]
    # 4) patrón por banda: 3+ ataques por la misma banda en 10 minutos
    last_fl = {}
    att = [(p["start"], p["team"], side_of(p["team"], p["start"] + sec(2))) for p in trans] + \
          [(b["start"], b["team"], side_of(b["team"], b["start"])) for b in boxes]
    att = [x for x in att if x[2]]
    att.sort()
    for f_, k_, sd in att:
        same = [x for x in att if x[1] == k_ and x[2] == sd and f_ - sec(600) <= x[0] <= f_]
        if len(same) >= 3 and f_ - last_fl.get((k_, sd), -10**9) > sec(1200):
            add(f_ + sec(8), 3, "story_flank", dict(W=team[k_], side=sd), 15, 1, speaker="co")
            last_fl[(k_, sd)] = f_
    # 5) partido plano: 8+ minutos sin llegadas al área de nadie
    bstarts = sorted(b["start"] for b in boxes)
    prev_b = 0
    for bs in bstarts + [n - 1]:
        gap = bs - prev_b
        if gap > sec(480):
            add(prev_b + sec(480), 3, "story_flat", dict(m=words(8)), 60, 1, speaker="co")
        prev_b = bs
    # 6) al empezar la segunda parte, cómo fue la primera
    if half:
        bA = sum(1 for b in boxes if b["team"] == "A" and b["start"] < half)
        bB = sum(1 for b in boxes if b["team"] == "B" and b["start"] < half)
        add(half + sec(25), 3, "story_halves", dict(A=team["A"], B=team["B"], bA=words(bA), bB=words(bB)), 60, 1, speaker="co")

    # ---------- contexto del partido: solo si el usuario lo ha dado ----------
    def ordinal(n):
        return "top" if n == 1 else ("bottom" if False else _ORD.get(n, words(n)))
    tA, tB = ctx["teams"]["A"], ctx["teams"]["B"]
    comp = ", ".join(x for x in (ctx.get("competition"), ctx.get("round")) if x)
    if comp or ctx.get("stakes"):
        add(sec(9), 9, "ctx_intro", dict(competition_round=comp or "An important one",
                                         stakes=(ctx.get("stakes") or "").rstrip(".") + "." if ctx.get("stakes") else ""),
            60, 1)
    pre = []                                             # para los primeros minutos, por turnos del comentarista
    if tA["position"] and tB["position"] and tA["points"] is not None and tB["points"] is not None:
        pre.append(("ctx_table", dict(A=team["A"], B=team["B"], posA=ordinal(tA["position"]), posB=ordinal(tB["position"]),
                                       ptsA=words(tA["points"]), ptsB=words(tB["points"]))))
    for k_ in "AB":
        t_ = ctx["teams"][k_]
        if streak_words(t_["form"] or ""):
            pre.append(("ctx_streak", dict(W=team[k_], streak=streak_words(t_["form"]))))
        elif form_words(t_["form"] or ""):
            pre.append(("ctx_form", dict(W=team[k_], form=form_words(t_["form"]))))
    h2h = ctx["head_to_head"]
    if None not in (h2h["A_wins"], h2h["B_wins"], h2h["draws"]):
        pre.append(("ctx_h2h", dict(A=team["A"], B=team["B"], a=words(h2h["A_wins"]), b=words(h2h["B_wins"]), d=words(h2h["draws"]))))
    if h2h["last"]:
        pre.append(("ctx_h2h_last", dict(last=h2h["last"][0].lower() + h2h["last"][1:].rstrip(".") + ".")))
    for j_, (kind_, kw_) in enumerate(pre):
        add(sec(40 + 50 * j_), 4, kind_, kw_, 90, 1, speaker="co")
    later = [("ctx_team_note", dict(W=team[k_], note=ctx["teams"][k_]["note"].rstrip(".") + ".")) for k_ in "AB" if ctx["teams"][k_]["note"]]
    later += [("ctx_note", dict(note=nt["text"].rstrip(".") + ".")) for nt in ctx["notes"] if nt["say"]]
    for j_, (kind_, kw_) in enumerate(later):            # repartidas: una cada ~8 min a partir del minuto 6
        add(sec(360 + 480 * j_), 3, kind_, kw_, 240, 1, speaker="co")
    seen_pl = set()                                      # notas de jugador: la primera vez que se nombra a ese jugador
    for e in d["events"]:
        for idx_ in (e.get("src"), e.get("dst")):
            if idx_ is None or not (0 <= idx_ < len(tracks)):
                continue
            lab = tracks[idx_]["label"]
            note = (ctx["players"].get(lab) or {}).get("note")
            if note and name_of(idx_) and lab not in seen_pl:
                seen_pl.add(lab)
                add(e["frame"] + sec(3), 3, "ctx_player", dict(name=name_of(idx_), note=note.rstrip(".") + "."), 20, 1,
                    speaker="co")
    pts = {k_: ctx["teams"][k_]["points"] for k_ in "AB"}
    for sh in shots_l:                                   # tras un gol, qué supondría en la tabla
        if sh["outcome"] == "gol" and pts[sh["team"]] is not None:
            g_ = score_at(sh["end"] + 1)
            k_ = "A" if g_["A"] > g_["B"] else "B" if g_["B"] > g_["A"] else None
            if k_:
                add(sh["end"] + sec(45), 3, "ctx_goal_table", dict(W=team[k_], pts=words(pts[k_] + 3)), 60, 1, speaker="co")
    cands.sort(key=lambda c: (c["f"], -c["prio"]))

    # ---------- datos acumulados HASTA el instante ----------
    cumA = np.cumsum(poss_team == 0); cumB = np.cumsum(poss_team == 1)

    def poss_between(f0, f1):
        f1 = min(f1, n - 1)
        a = cumA[f1] - (cumA[f0 - 1] if f0 > 0 else 0)
        b = cumB[f1] - (cumB[f0 - 1] if f0 > 0 else 0)
        return int(a), int(b)

    def count(kind, k, f1, f0=0):
        return sum(1 for p in d["phases"] if p["type"] == kind and p["team"] == k and f0 <= p["start"] < f1)

    def static_min(k, f):
        return sum(min(p["end"], f) - p["start"] for p in d["phases"]
                   if p["type"] == "ataque_estatico" and p["team"] == k and p["start"] <= f) / fps / 60

    def poss_sentence(f0, f1):
        a, b = poss_between(f0, f1)
        if a + b == 0:
            return None
        P = "A" if a >= b else "B"; sh = share_words(max(a, b) / (a + b))
        return f"{team[P]} had {sh}" if sh else "Possession was fairly even"
    said: dict = {}

    def stat_kw(kind, f):
        """(plantilla, kwargs) de un dato, o None si no aporta nada nuevo (mismo valor ya dicho, poca cobertura…)."""
        if kind == "stat_poss":
            a, b = poss_between(0, f)
            if a + b < 120 * fps or f < sec(300):
                return None
            P = "A" if a >= b else "B"; sh = share_words(max(a, b) / (a + b))
            if said.get(kind) == (P, sh):
                return None
            said[kind] = (P, sh)
            return ("stat_poss", dict(P=team[P], share=sh)) if sh else ("stat_even", {})
        if kind == "stat_box":
            k = "A" if count("llegada_area", "A", f) >= count("llegada_area", "B", f) else "B"
            nb = count("llegada_area", k, f)
            if nb < 5 or said.get((kind, k)) == nb:
                return None
            said[(kind, k)] = nb
            return kind, dict(W=team[k], n=words(nb))
        if kind == "stat_trans":
            f0 = half if (half and f >= half) else 0
            k = "A" if count("transicion_ofensiva", "A", f, f0) >= count("transicion_ofensiva", "B", f, f0) else "B"
            nt = count("transicion_ofensiva", k, f, f0)
            if not (2 <= nt <= 12) or said.get((kind, k, f0)) == nt:
                return None
            said[(kind, k, f0)] = nt
            return kind, dict(W=team[k], n=words(nt), ord=_ORD[nt])
        if kind == "stat_static":
            k = "A" if static_min("A", f) >= static_min("B", f) else "B"
            m = int(static_min(k, f))
            if m < 2 or said.get((kind, k)) == m:
                return None
            said[(kind, k)] = m
            return kind, dict(W=team[k], L=team[other[k]], m=words(m))
        if kind == "momentum":                           # dos ventanas completas de 5 min
            w = sec(300); e1 = (f // w) * w; e0 = e1 - w; s0 = e0 - w
            if s0 < 0 or said.get(kind) == e1:
                return None
            a1, b1 = poss_between(e0, e1 - 1); a0, b0 = poss_between(s0, e0 - 1)
            if (a1 + b1) < 0.6 * w or (a0 + b0) < 0.6 * w:
                return None
            for k, x1, x0 in (("A", a1 / (a1 + b1), a0 / (a0 + b0)), ("B", b1 / (a1 + b1), b0 / (a0 + b0))):
                nb = count("llegada_area", k, e1, e0)
                if x1 - x0 >= 0.15 and x1 > 0.5 and nb >= 2:
                    said[kind] = e1
                    return kind, dict(W=team[k], n=words(nb), m=words(int(round(e1 / fps / 60))))
        return None

    def render(c):
        kind, kw = c["kind"], dict(c["kw"])
        if kind in ("half_time", "full_time"):
            f1 = kw["upto"]
            bA, bB = count("llegada_area", "A", f1), count("llegada_area", "B", f1)
            lead, lag = ("A", "B") if bA >= bB else ("B", "A")
            box = f"{team[lead]} reached the area {words(max(bA, bB))} times, {team[lag]} {words(min(bA, bB))}"
            if kind == "full_time" and half:
                h2A, h2B = count("llegada_area", "A", f1, half), count("llegada_area", "B", f1, half)
                box += f". Since the change of ends, {words(h2A)} for {team['A']} and {words(h2B)} for {team['B']}"
            sc = score_words(score_at(f1))
            if kind == "full_time":
                sc = sc.replace(" lead ", " win ").replace("It's goalless", "It finished goalless") \
                       .replace("It's ", "It finished ")
            if kind == "full_time":
                g_ = score_at(f1); w_ = "A" if g_["A"] > g_["B"] else "B" if g_["B"] > g_["A"] else None
                if w_ and pts[w_] is not None:
                    box += f". That result takes {team[w_]} to {words(pts[w_] + 3)} points"
                elif not w_ and pts["A"] is not None and pts["B"] is not None:
                    box += f". A point each: {team['A']} on {words(pts['A'] + 1)}, {team['B']} on {words(pts['B'] + 1)}"
            kw = dict(score=sc, box=box, poss=poss_sentence(0, f1 - 1) or "Possession was hard to call")
        return pick(kind, **kw)

    # un mismo dato no se repite en FACT_COOLDOWN, venga del comentarista, de una charla o de un dato suelto
    FACT_GROUP = {"stat_poss": "poss", "stat_even": "poss", "chat_poss_q": "poss", "story_contrast": "poss",
                  "co_goal_context": "poss", "co_compact": "shape", "co_stretched": "shape", "chat_shape_q": "shape",
                  "co_passes": "pass", "chat_pass_q": "pass", "co_territory": "terr", "chat_terr_q": "terr",
                  "co_press": "press", "chat_press_q": "press", "press": "press_live", "co_break_against": "break",
                  "chat_break_q": "break", "stat_box": "box", "chat_box_q": "box", "story_pressure": "box",
                  "co_shots": "shots", "co_shots_good": "shots", "chat_shots_q": "shots", "co_wide": "wide"}
    FACT_COOLDOWN = 240.0
    last_fact: dict = {}
    goal_ends = [sh["end"] / fps for sh in shots_l if sh["outcome"] == "gol"]

    def fact_free(kind, t_):
        g = FACT_GROUP.get(kind)
        return g is None or t_ - last_fact.get(g, -1e9) >= FACT_COOLDOWN

    def after_goal(t_):
        return any(0 <= t_ - ge < 40 for ge in goal_ends)

    chat_said: dict = {}
    chat_order = ["poss", "shape", "terr", "press", "shots", "break", "pass", "box"]

    def chat_topic(f):
        """(pregunta, respuesta) de una charla con un dato que no se haya dicho ya con el mismo valor."""
        h0 = half if (half and f >= half) else 0
        pick.rng.shuffle(chat_order)
        t_ = f / fps
        for tp in chat_order:
            if not fact_free(f"chat_{tp}_q", t_):
                continue
            if tp == "poss":
                a_, b_ = poss_between(0, f)
                if a_ + b_ < 120 * fps:
                    continue
                P = "A" if a_ >= b_ else "B"; sh = share_words(max(a_, b_) / (a_ + b_))
                val = (P, sh)
                if not sh or chat_said.get(tp) == val:
                    continue
                chat_said[tp] = val
                kw = dict(P=team[P], L=team[other[P]], share=sh)
                return ("chat_poss_q", kw), ("chat_poss_a", kw)
            if tp == "shape":
                for k_ in "AB":
                    w0 = max(0, f - sec(120)); mask = poss_team[w0:f] == (1 - K[k_])
                    dd = dep[k_][w0:f][mask]; dd = dd[~np.isnan(dd)]
                    if len(dd) >= 30 * fps and 18 <= np.median(dd) <= 27 and abs((chat_said.get((tp, k_)) or -99) - np.median(dd)) > 3:
                        chat_said[(tp, k_)] = int(np.median(dd))
                        kw = dict(W=team[k_], d=words(round(float(np.median(dd)))))
                        return ("chat_shape_q", kw), ("chat_shape_a", kw)
            if tp == "terr":
                w5 = max(0, f - sec(300))
                for k_ in "AB":
                    fs_ = np.arange(w5, f)[poss_team[w5:f] == K[k_]]
                    if len(fs_) < 60 * fps:
                        continue
                    a2 = adv(k_, fs_); a2 = a2[~np.isnan(a2)]
                    sh = float((a2 >= L_PITCH * 2 / 3).mean()) if len(a2) else 0
                    pv = int(round(100 * sh, -1))
                    if sh >= 0.3 and chat_said.get((tp, k_)) != pv:
                        chat_said[(tp, k_)] = pv
                        kw = dict(W=team[k_], L=team[other[k_]], p=words(pv))
                        return ("chat_terr_q", kw), ("chat_terr_a", kw)
            if tp == "press":
                for k_ in "AB":
                    nb = sum(1 for m in press_m if m["team"] == k_ and h0 <= m["start"] <= f)
                    if nb >= 4 and chat_said.get((tp, k_)) != nb and nb - (chat_said.get((tp, k_)) or 0) >= 4:
                        chat_said[(tp, k_)] = nb
                        kw = dict(W=team[k_], n=words(nb))
                        return ("chat_press_q", kw), ("chat_press_a", kw)
            if tp == "shots":
                for k_ in "AB":
                    mine = [x for x in shots_l if x["team"] == k_ and x["end"] <= f]
                    n_, m_ = len(mine), sum(x["outcome"] != "fuera" for x in mine)
                    if n_ >= 3 and m_ / n_ <= 0.5 and chat_said.get((tp, k_)) != n_:
                        chat_said[(tp, k_)] = n_
                        kw = dict(W=team[k_], n=words(n_), m=words(m_))
                        return ("chat_shots_q", kw), ("chat_shots_a", kw)
            if tp == "break":
                for k_ in "AB":
                    nb = sum(1 for p in trans if p["team"] == k_ and h0 <= p["start"] <= f)
                    if nb >= 4 and nb - (chat_said.get((tp, k_)) or 0) >= 3:
                        chat_said[(tp, k_)] = nb
                        kw = dict(W=team[k_], L=team[other[k_]], n=words(nb))
                        return ("chat_break_q", kw), ("chat_break_a", kw)
            if tp == "pass":
                cA = sum(1 for e in passes if e["team"] == "A" and h0 <= e["frame"] <= f)
                cB = sum(1 for e in passes if e["team"] == "B" and h0 <= e["frame"] <= f)
                k_ = "A" if cA >= cB else "B"
                hi, lo = max(cA, cB), min(cA, cB)
                if hi >= 20 and hi >= 1.4 * max(1, lo) and hi - (chat_said.get(tp) or 0) >= 25:
                    chat_said[tp] = hi
                    kw = dict(W=team[k_], L=team[other[k_]], n=words(hi), m=words(lo))
                    return ("chat_pass_q", kw), ("chat_pass_a", kw)
            if tp == "box":
                for k_ in "AB":
                    nb = sum(1 for b in boxes if b["team"] == k_ and b["start"] <= f)
                    if nb >= 6 and nb - (chat_said.get((tp, k_)) or 0) >= 5:
                        chat_said[(tp, k_)] = nb
                        scored = score_at(f)[k_] > 0
                        kw = dict(W=team[k_], n=words(nb))
                        return ("chat_box_q", kw), ("chat_box_a_scored" if scored else "chat_box_a", kw)
        return None

    def base_of(kind):
        if kind.startswith("story_") and kind not in ("story_time",):
            return "story"
        if kind.startswith("flow_"):
            return "flow"
        if kind.startswith("chat_"):
            return "chat_" + ("a" if kind.endswith("_a") or kind.endswith("_scored") else "q")
        if kind.startswith("co_"):
            return "co"                                  # el comentarista no habla más de una vez cada 18 s
        return kind.split("_")[0] if kind.startswith(("recover", "static")) else kind

    # ---------- planificación: una voz, sin solapes, comprobación al hablar ----------
    lines, busy, i, pending, last_stat, last_t = [], 0.0, 0, [], -1e9, {}
    last_chat = -1e9
    zone_state = (None, None, 0.0)
    t, end_t = 0.0, n / fps
    while t < end_t:
        f = min(int(t * fps), n - 1)
        while i < len(cands) and cands[i]["f"] <= f:
            pending.append(cands[i]); i += 1
        pending = [c for c in pending if t - c["f"] / fps <= c["stale"]]

        def ok(c):
            if c["prio"] <= 4 and t < busy + BREATH_S:
                return False
            if t - last_t.get(base_of(c["kind"]), -1e9) < COOLDOWN.get(base_of(c["kind"]), 0):
                return False
            if lines and lines[-1]["kind"] == c["kind"] and not c["kind"].startswith("pass") and t - lines[-1]["t"] < 10:
                return False
            if c["check"] and not in_control(c["check"], f):
                return False                               # el balón ya no es suyo: la frase quedó vieja
            if not fact_free(c["kind"], t):
                return False                               # ese dato ya se ha dicho hace poco
            if after_goal(t) and (c["kind"].startswith(("flow_", "chat_", "seq_role", "switch", "ambient"))
                                  or (c["kind"].startswith("co_") and not c["kind"].startswith("co_goal"))):
                return False                               # celebración y saque: no se narra juego menudo
            return True
        # una jugada importante corta al comentarista o a una frase menor (como hace un locutor de verdad)
        if t < busy and lines and lines[-1]["prio"] <= 4 and "cut" not in lines[-1]:
            urgent = [c for c in pending if c["prio"] >= PREEMPT_PRIO and ok(c)]
            if urgent:
                lines[-1]["cut"] = round(max(0.3, t - lines[-1]["t"]), 2)
                busy = t
        ready = [c for c in pending if ok(c)] if t >= busy else []
        if ready:
            c = max(ready, key=lambda c: (c["prio"], c["f"]))
            pending.remove(c)
            text = render(c)
            if text:
                last_t[base_of(c["kind"])] = t
                if FACT_GROUP.get(c["kind"]):
                    last_fact[FACT_GROUP[c["kind"]]] = t
                inten = INTENSITY.get(c["kind"], 0.15 if c["speaker"] == "co" else 0.2)
                if c["speaker"] == "lead" and not np.isnan(bx[f]) and poss_team[f] >= 0 and inten < 0.95:
                    a_now = float(adv("AB"[poss_team[f]], np.array([f]))[0])
                    inten = min(inten + 0.1, 0.95, inten + 0.1 * max(0.0, (a_now - L_PITCH / 2) / (L_PITCH / 2)))
                lines.append(dict(t=round(t, 2), text=text, kind=c["kind"], prio=c["prio"], energy=c["energy"],
                                  speaker=c["speaker"], intensity=round(inten, 2), level=level_of(inten)))
                busy = t + dur_of(text)
                if c.get("follow"):                         # la respuesta del comentarista, justo después
                    fk, fkw = c["follow"]
                    pending.append(dict(f=int((busy + 0.2) * fps), prio=9, kind=fk, kw=fkw, stale=6.0, energy=1,
                                        check=None, speaker="co"))
                if c["kind"] == "trans_box":               # la contra ya llegó: su frase de apertura sobra
                    pending = [q for q in pending if q["kind"] != "transition"]
        elif t >= busy + BREATH_S + 1.0 and t - last_chat >= CHAT_EVERY_S and not after_goal(t) and (topic := chat_topic(f)):
            (qk, qkw), (ak, akw) = topic
            last_chat = t
            pending.append(dict(f=f, prio=5, kind=qk, kw=qkw, stale=2.0, energy=1, check=None, speaker="lead",
                                follow=(ak, akw)))
        elif t >= busy + BREATH_S and t - (lines[-1]["t"] if lines else 0) >= QUIET_S:
            txt, kind = None, "stat"
            if t - last_stat >= STATS_EVERY_S:
                rest = ["stat_poss", "stat_box", "stat_trans", "stat_static"]
                for sk in ["momentum"] + pick.rng.sample(rest, len(rest)):
                    r = stat_kw(sk, f) if fact_free(sk, t) else None
                    if r:
                        txt, kind, last_stat = pick(r[0], **r[1]), r[0], t
                        break
            if not txt and poss_team[f] >= 0 and not np.isnan(bx[f]):
                k = "AB"[poss_team[f]]
                a = float(adv(k, np.array([f]))[0])
                z = "zone_own" if a < 35 else "zone_mid" if a < 70 else "zone_att"
                if zone_state[:2] != (k, z):
                    zone_state = (k, z, t)
                elif t - zone_state[2] >= 3 and t - last_t.get(("ambient", k, z), -1e9) >= COOLDOWN["ambient"]:
                    txt, kind = pick(z, W=team[k]), "ambient"; last_t[("ambient", k, z)] = t
            if txt:
                lines.append(dict(t=round(t, 2), text=txt, kind=kind, prio=1, energy=1,
                                  speaker="co" if kind.startswith(("stat", "momentum")) else "lead", intensity=0.1, level=1))
                busy = t + dur_of(txt)
        t += 0.2
    return lines


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("clip"); ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    lines = build(a.clip, a.seed)
    dst = ROOT / "output" / a.clip / "commentary_en.json"
    dst.write_text(json.dumps(dict(lang="en-GB", lines=lines), indent=1, ensure_ascii=False))
    talk = sum(dur_of(l["text"]) for l in lines)
    kinds = pd.Series([l["kind"] for l in lines]).value_counts().to_dict()
    print(f"{len(lines)} frases · {talk / 60:.1f} min de voz · {kinds}")
    for l in lines[:45]:
        print(f"{int(l['t'] // 60):02d}:{l['t'] % 60:04.1f} [{l['energy']}] {l['text']}")
