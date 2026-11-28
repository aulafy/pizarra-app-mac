"""Alineaciones y sucesos oficiales del partido (ESPN, datos públicos): nombres de los jugadores encima de sus cabezas.

La retransmisión no siempre enseña las alineaciones (analytics/lineups.py lee el grafismo cuando sale). Con la fecha y
los nombres de los equipos se busca el partido en el marcador público de ESPN y se leen:
  - el dibujo de cada equipo y su once, con dorsal y sitio (RB, CD-R, AM-L, CF-R...), y el banquillo;
  - los cambios, goles (con asistencia), penaltis y tarjetas, con el segundo exacto del reloj del partido.

Con eso, cada puesto detectado (analytics/roles.py) recibe el nombre del jugador que lo ocupaba en ese momento (los
cambios relevan al que sale en su puesto) y cada track de jugador, el de su puesto mayoritario: "9 Haaland".
El emparejamiento puesto oficial ↔ puesto detectado es una asignación húngara de posiciones normalizadas, como la de
las alineaciones del grafismo. Es aproximado: si dos jugadores se intercambian la banda, el nombre sigue al puesto.
"""
from __future__ import annotations

import json
import re
import unicodedata
import urllib.request
from datetime import datetime

import numpy as np
from scipy.optimize import linear_sum_assignment

API = "https://site.api.espn.com/apis/site/v2/sports/soccer/{league}/{what}"
# competiciones donde buscar (la de la ficha primero si se reconoce)
LEAGUES = {"fa cup": "eng.fa", "premier": "eng.1", "championship": "eng.2", "league cup": "eng.league_cup",
           "carabao": "eng.league_cup", "champions": "uefa.champions", "europa league": "uefa.europa",
           "conference": "uefa.europa.conf", "laliga": "esp.1", "la liga": "esp.1", "copa del rey": "esp.copa_del_rey",
           "serie a": "ita.1", "bundesliga": "ger.1", "ligue 1": "fra.1", "eredivisie": "ned.1", "mundial": "fifa.world",
           "world cup": "fifa.world", "eurocopa": "uefa.euro", "euro ": "uefa.euro", "amistoso": "fifa.friendly",
           "friendly": "fifa.friendly", "nations league": "uefa.nations"}
DEFAULT_LEAGUES = ["eng.1", "eng.fa", "eng.league_cup", "uefa.champions", "uefa.europa", "esp.1", "ita.1", "ger.1",
                   "fra.1", "fifa.friendly"]
UA = {"User-Agent": "Mozilla/5.0 (Macintosh) Pizarra"}


def _get(url: str, timeout: float = 20) -> dict:
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
        return json.loads(r.read().decode())


# selecciones y clubes con nombre distinto en español (la ficha) y en inglés (ESPN)
ALIASES = {"inglaterra": "england", "japon": "japan", "espana": "spain", "alemania": "germany", "francia": "france",
           "italia": "italy", "paises bajos": "netherlands", "holanda": "netherlands", "brasil": "brazil",
           "belgica": "belgium", "croacia": "croatia", "escocia": "scotland", "gales": "wales", "irlanda": "ireland",
           "suiza": "switzerland", "suecia": "sweden", "noruega": "norway", "dinamarca": "denmark", "polonia": "poland",
           "marruecos": "morocco", "estados unidos": "united states", "eeuu": "united states", "mexico": "mexico",
           "corea del sur": "south korea", "turquia": "turkey", "grecia": "greece", "egipto": "egypt",
           "camerun": "cameroon", "sudafrica": "south africa", "arabia saudi": "saudi arabia", "uruguay": "uruguay",
           "bayern munich": "bayern munich", "bayern de munich": "bayern munich", "atletico de madrid": "atletico madrid",
           "atletico madrid": "atletico madrid", "inter de milan": "internazionale", "inter": "internazionale",
           "juventus de turin": "juventus", "manchester united": "manchester united", "man utd": "manchester united",
           "man city": "manchester city", "tottenham": "tottenham hotspur", "spurs": "tottenham hotspur",
           "wolves": "wolverhampton wanderers", "newcastle": "newcastle united", "west ham": "west ham united",
           "brighton": "brighton hove albion", "nottingham forest": "nottingham forest", "psg": "paris saint germain",
           "paris saint germain": "paris saint germain", "oporto": "fc porto", "benfica": "benfica"}


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z0-9 ]+", " ", s).strip()
    s = ALIASES.get(s, s)
    s = re.sub(r"\b(fc|cf|afc|club|de|the|cd|ud|sd|sc)\b", " ", s)
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def name_score(a: str, b: str) -> float:
    """Parecido entre dos nombres de equipo (palabras en común; 'Man City' ~ 'Manchester City')."""
    wa, wb = set(_norm(a).split()), set(_norm(b).split())
    if not wa or not wb:
        return 0.0
    hit = sum(1 for x in wa if any(y.startswith(x) or x.startswith(y) for y in wb))
    return hit / max(len(wa), len(wb))


def find_event(date: str, team_a: str, team_b: str, competition: str = "") -> tuple[str, str] | None:
    """(liga, id de partido) del partido de esa fecha (AAAA-MM-DD) entre esos equipos, o None."""
    day = date.replace("-", "")[:8]
    comp = (competition or "").lower()
    leagues = [v for k, v in LEAGUES.items() if k in comp]
    leagues += [x for x in DEFAULT_LEAGUES if x not in leagues]
    best = None
    for lg in leagues:
        try:
            sb = _get(API.format(league=lg, what="scoreboard") + f"?dates={day}")
        except Exception:  # noqa: BLE001
            continue
        for ev in sb.get("events", []):
            names = [c["team"]["displayName"] for c in ev["competitions"][0]["competitors"]]
            pairs = [(name_score(team_a, names[0]), name_score(team_b, names[1])),
                     (name_score(team_a, names[1]), name_score(team_b, names[0]))]
            ok = [a + b for a, b in pairs if min(a, b) >= 0.75]   # los dos equipos (Man City ≠ Man United)
            sc = max(ok) if ok else 0.0
            if sc >= 1.5 and (best is None or sc > best[0]):
                best = (sc, lg, ev["id"])
        if best and best[0] >= 2.0:
            break
    return (best[1], best[2]) if best else None


def short_name(ath: dict) -> str:
    """Nombre para encima de la cabeza: el apellido ('Haaland', 'van Dijk'); si es de una palabra, tal cual ('Rodri')."""
    full = ath.get("displayName") or ath.get("fullName") or ""
    last = ath.get("lastName") or ""
    if not last or " " not in full.strip():
        return full.strip()
    return last.strip()


def parse(summary: dict) -> dict:
    """Resumen de ESPN → {teams: [{name, home, formation, players: [...]}], events: [...]}."""
    teams = []
    for r in summary.get("rosters", []):
        pl = []
        for p in r.get("roster", []):
            a = p.get("athlete", {})
            pl.append(dict(id=a.get("id"), num=int(p["jersey"]) if str(p.get("jersey", "")).isdigit() else None,
                           name=a.get("displayName"), short=short_name(a), pos=(p.get("position") or {}).get("abbreviation"),
                           place=p.get("formationPlace"), starter=bool(p.get("starter"))))
        teams.append(dict(name=r["team"]["displayName"], home=r.get("homeAway") == "home", formation=r.get("formation"),
                          players=pl))
    events = []
    for e in summary.get("keyEvents", []):
        kind = (e.get("type") or {}).get("type") or (e.get("type") or {}).get("text", "")
        per = (e.get("period") or {}).get("number")
        clock = (e.get("clock") or {}).get("value")
        parts = [(x.get("athlete") or {}).get("id") for x in e.get("participants") or []]
        events.append(dict(kind=str(kind).lower(), text=(e.get("type") or {}).get("text"), period=per,
                           clock_s=float(clock) if clock is not None else None,
                           minute=(e.get("clock") or {}).get("displayValue"),
                           team=(e.get("team") or {}).get("displayName"), athletes=parts,
                           scoring=bool(e.get("scoringPlay")), wall=e.get("wallclock")))
    _period_times(events)
    return dict(teams=teams, events=events)


def _period_times(events: list[dict]) -> None:
    """t_s: segundos desde el saque inicial de su parte. El reloj de ESPN no cuenta el descuento (un gol en el 45+2
    lleva 2700 s); la hora real (wallclock) sí: t = hora − hora del saque de esa parte."""
    from datetime import datetime as _dt

    def w(e):
        try:
            return _dt.fromisoformat(e["wall"].replace("Z", "+00:00")).timestamp() if e.get("wall") else None
        except ValueError:
            return None
    start = {}
    k1 = next((e for e in events if "kickoff" in (e["text"] or "").lower() and e["period"] == 1 and w(e)), None)
    if k1:
        start[1] = w(k1)
    k2 = next((e for e in events if "2nd half" in (e["text"] or "").lower() and w(e)), None)
    if k2:
        start[2] = w(k2)
    elif any(e["period"] == 2 and w(e) and e["clock_s"] is not None for e in events):
        # hora del saque de la segunda parte: la mínima de (hora − (reloj − 45 min)) de sus sucesos sin descuento
        start[2] = min(w(e) - (e["clock_s"] - 2700) for e in events
                       if e["period"] == 2 and w(e) and e["clock_s"] is not None and "+" not in (e["minute"] or ""))
    for e in events:
        base = 0 if e["period"] == 1 else 2700
        t = None
        if w(e) and e["period"] in start:
            t = w(e) - start[e["period"]]
        if (t is None or t < 0) and e["clock_s"] is not None:
            t = e["clock_s"] - base
        e["t_s"] = t


def fetch(date: str, team_a: str, team_b: str, competition: str = "") -> dict | None:
    """Busca y lee el partido. Devuelve el resumen procesado con la correspondencia equipo A/B, o None."""
    found = find_event(date, team_a, team_b, competition)
    if not found:
        return None
    lg, eid = found
    data = parse(_get(API.format(league=lg, what="summary") + f"?event={eid}"))
    # equipo A/B de la ficha ↔ equipo de ESPN
    t0, t1 = data["teams"][0]["name"], data["teams"][1]["name"]
    straight = name_score(team_a, t0) + name_score(team_b, t1) >= name_score(team_a, t1) + name_score(team_b, t0)
    data["side"] = {"A": 0 if straight else 1, "B": 1 if straight else 0}
    data.update(source="ESPN", league=lg, event=eid, fetched=datetime.now().isoformat(timespec="seconds"))
    return data


# ---------- puesto oficial → posición normalizada ----------
def _rank(pos: str) -> float:
    """Línea del sitio oficial: 0 defensa … 3 delantera."""
    p = (pos or "").upper()
    if p in ("G", "GK"):
        return -1
    if p in ("RB", "LB", "RWB", "LWB") or p.startswith("CD") or p in ("D", "CB", "SW"):
        return 0
    if p.startswith("DM"):
        return 1
    if p.startswith("CM") or p in ("LM", "RM", "M"):
        return 1.5
    if p.startswith("AM") or p in ("RW", "LW"):
        return 2
    return 3                                               # F, CF, CF-L, ST...


def _side(pos: str) -> float:
    """Lado: + izquierda, − derecha, 0 centro (convención de roles.rel: lateral positivo = izquierda). Los de banda
    (LB, RW…) valen ±1 y los de un lado del centro (CD-L, CM-R…) ±0,5: un lateral queda por fuera de su central."""
    p = (pos or "").upper()
    if p in ("LB", "LWB", "LM", "LW"):
        return 1.0
    if p in ("RB", "RWB", "RM", "RW"):
        return -1.0
    if p.endswith("-L"):
        return 0.5
    if p.endswith("-R"):
        return -0.5
    return 0.0


def template(players: list[dict], formation: str | None) -> dict[str, tuple[float, float]]:
    """{id: (profundidad, lateral)} de los jugadores de campo según el dibujo oficial y su sitio."""
    out = [p for p in players if _rank(p["pos"]) >= 0]
    rows = [int(x) for x in re.findall(r"\d", formation or "")] or []
    if sum(rows) != len(out):
        rows = []
    out.sort(key=lambda p: (_rank(p["pos"]), -_side(p["pos"])))
    if not rows:                                            # sin dibujo fiable: una fila por línea
        groups: dict = {}
        for p in out:
            groups.setdefault(_rank(p["pos"]), []).append(p)
        rows_p = [groups[k] for k in sorted(groups)]
    else:
        rows_p, i = [], 0
        for n in rows:
            rows_p.append(out[i:i + n]); i += n
    res = {}
    nr = len(rows_p)
    for ri, row in enumerate(rows_p):
        depth = -11.0 + 21.0 * ri / max(1, nr - 1)
        row = sorted(row, key=lambda p: _side(p["pos"]))   # derecha (−) … izquierda (+)
        k = len(row)
        width = 36.0 if k >= 4 else 30.0 if k == 3 else 14.0 if k == 2 else 0.0
        if k == 2 and all(abs(_side(p["pos"])) > 0 and _rank(p["pos"]) == 0 for p in row):
            width = 36.0                                    # dos laterales sin centrales (raro)
        for j, p in enumerate(row):
            lat = 0.0 if k == 1 else -width / 2 + width * j / (k - 1)
            res[p["id"]] = (depth, lat)
    return res


def assign(players: list[dict], formation: str | None, roles: list[dict]) -> dict[str, str]:
    """{nombre del puesto detectado: id del jugador oficial} para el once (asignación húngara)."""
    tpl = template(players, formation)
    ids = list(tpl)
    if not ids or not roles:
        return {}
    L = np.array([tpl[i] for i in ids], float)
    R = np.array([r["rel"] for r in roles], float)

    def norm(z):
        lo, hi = z.min(0), z.max(0)
        return (z - (lo + hi) / 2) / np.maximum((hi - lo) / 2, 1e-6)
    cost = ((norm(L)[:, None, :] - norm(R)[None, :, :]) ** 2 * np.array([1.0, 0.8])).sum(-1)
    r, c = linear_sum_assignment(cost)
    return {roles[j]["name"]: ids[i] for i, j in zip(r, c)}


def label(p: dict) -> str:
    return f"{p['num']} {p['short']}" if p.get("num") is not None else p["short"]


def timeline(data: dict, k: str, role_to_id: dict[str, str]) -> list[dict]:
    """Quién ocupa cada puesto a lo largo del partido: [{role, id, period, from_s}] (from_s = reloj del partido)."""
    team = data["teams"][data["side"][k]]
    out = [dict(role=r, id=i, period=1, from_s=0.0) for r, i in role_to_id.items()]
    cur = dict(role_to_id)
    for e in sorted((e for e in data["events"] if "substitution" in e["kind"] and e["team"] == team["name"]
                     and len(e["athletes"]) >= 2 and e["clock_s"] is not None),
                    key=lambda e: (e["period"] or 0, e["clock_s"])):
        p_in, p_out = e["athletes"][0], e["athletes"][1]
        role = next((r for r, i in cur.items() if i == p_out), None)
        if role is None:
            continue
        cur[role] = p_in
        out.append(dict(role=role, id=p_in, period=e["period"], from_s=e["clock_s"]))
    return out


# ---------- reloj del partido ↔ fotograma del vídeo ----------
def clock_mapper(meta: dict, fps: float, halftime_frame: int | None, kickoffs: list[int]):
    """Funciones fotograma → (parte, segundos del reloj del partido) y (parte, segundos) → fotograma.

    Con el reloj del marcador (meta['scoreboard']['clock']: tramos vídeo→reloj, analytics/scoreboard.py) se usa ese.
    Sin él: la primera parte empieza al principio del vídeo y la segunda en el saque de centro reconocido tras el
    descanso (o, si no se vio, en el cambio de campo de los equipos)."""
    from .scoreboard import match_clock
    sb = meta.get("scoreboard") or {}
    segs = sb.get("clock") or []
    ko2 = None
    if halftime_frame:
        after = [k for k in kickoffs if k >= halftime_frame - 60 * fps]
        ko2 = min(after) if after else int(halftime_frame)

    def to_clock(f: int) -> tuple[int, float]:
        c = match_clock(f / fps, sb) if segs else None
        if c is not None:
            per = 2 if (ko2 is not None and f >= ko2) or (ko2 is None and c >= 47 * 60) else 1
            return per, float(c)
        if ko2 is not None and f >= ko2:
            return 2, 45 * 60 + (f - ko2) / fps
        return 1, f / fps

    def period_frame(period: int, t: float) -> int | None:
        """Fotograma a t segundos del saque de esa parte (para goles en el descuento)."""
        if not segs:
            if period == 2:
                return None if ko2 is None else int(ko2 + t * fps)
            return int(t * fps)
        return to_frame(period, t + (0 if period == 1 else 2700))

    def to_frame(period: int, s: float) -> int | None:
        for sg in segs:
            t = s - sg["offset"]
            if sg["from_s"] - 30 <= t <= sg["to_s"] + 30:
                f = int(t * fps)
                if ko2 is None or (period == 2) == (f >= ko2):
                    return f
        if period == 2:
            return None if ko2 is None else int(ko2 + (s - 45 * 60) * fps)
        return int(s * fps)
    to_clock.period_frame = period_frame
    to_clock.ko2 = ko2
    return to_clock, to_frame


def holder(tl: list[dict], role: str, period: int, s: float) -> str | None:
    """Id del jugador que ocupaba el puesto en ese momento del partido."""
    cur = None
    for e in sorted((e for e in tl if e["role"] == role), key=lambda e: (e["period"], e["from_s"])):
        if (e["period"], e["from_s"]) <= (period, s):
            cur = e["id"]
    return cur


def names_for_tracks(data: dict, roles: dict, roles_frames, tracks_meta: list[dict], to_clock) -> dict:
    """{track_id: {"name": "9 Haaland", "id": ...}} para los tracks de jugador con puesto, y por equipo el emparejamiento
    puesto → jugador del once (para la tabla de puestos)."""
    out, lineup_names, gk_names, role_of, tls, byids = {}, {}, {}, {}, {}, {}
    for k in ("A", "B"):
        if k not in data.get("side", {}) or not (roles.get(k) or {}).get("roles"):
            continue
        team = data["teams"][data["side"][k]]
        byid = {p["id"]: p for p in team["players"]}
        starters = [p for p in team["players"] if p["starter"]]
        r2i = assign(starters, team.get("formation"), roles[k]["roles"])
        tl = timeline(data, k, r2i)
        tls[k], byids[k] = tl, byid
        for e in tl:
            role_of[(k, label(byid[e["id"]]))] = e["role"]
        lineup_names[k] = {r: label(byid[i]) for r, i in r2i.items()}
        gk = next((p for p in starters if _rank(p["pos"]) < 0), None)
        if gk:
            gk_names[k] = label(gk)
        rf = roles_frames[roles_frames["team"] == k]
        maj = rf.groupby("track_id")["role"].agg(lambda s: s.value_counts().idxmax())
        for t in tracks_meta:
            if t.get("team") != k:
                continue
            if t.get("role") == "goalkeeper" and gk:
                out[t["track_id"]] = dict(name=label(gk), id=gk["id"])
                continue
            role = maj.get(t["track_id"])
            if role is None:
                continue
            per, s = to_clock(t["mid_frame"])
            pid = holder(tl, role, per, s)
            if pid in byid:
                out[t["track_id"]] = dict(name=label(byid[pid]), id=pid, role=role)
    def holder_name(k, role, frame):
        if k not in tls:
            return None
        per, s_ = to_clock(frame)
        pid = holder(tls[k], role, per, s_)
        return label(byids[k][pid]) if pid in byids[k] else None
    return dict(tracks=out, lineup_names=lineup_names, gk=gk_names, role_of=role_of, holder_name=holder_name)


def goals(data: dict) -> list[dict]:
    """Goles oficiales: [{team: 'A'|'B', period, clock_s, scorer, minute, penalty}] (en propia meta, del rival)."""
    inv = {v: k for k, v in data.get("side", {}).items()}
    names = {i: t["name"] for i, t in enumerate(data["teams"])}
    idx = {t["name"]: i for i, t in enumerate(data["teams"])}
    out = []
    for e in data["events"]:
        if not e["scoring"] or "goal" not in (e["text"] or "").lower() and "penalty - scored" not in (e["text"] or "").lower():
            continue
        ti = idx.get(e["team"])
        if ti is None:
            continue
        side = inv.get(ti)
        scorer = next((p for t in data["teams"] for p in t["players"] if e["athletes"] and p["id"] == e["athletes"][0]), None)
        out.append(dict(team=side, period=e["period"], clock_s=e["clock_s"], t_s=e.get("t_s"), minute=e["minute"],
                        scorer=label(scorer) if scorer else None, team_name=names.get(ti),
                        penalty="penalty" in (e["text"] or "").lower()))
    return out


def import_for_match(m: dict, out_dir) -> dict:
    """Busca y guarda (out_dir/official.json) las alineaciones y sucesos oficiales de un partido de la biblioteca.
    Necesita fecha y nombres de los equipos en la ficha. Devuelve un resumen o lanza ValueError con el motivo."""
    from pathlib import Path
    date = (m.get("date") or "")[:10]
    teams = m.get("teams") or {}
    na, nb = (teams.get("A") or {}).get("name"), (teams.get("B") or {}).get("name")
    if not date or not na or not nb:
        raise ValueError("Faltan la fecha o los nombres de los equipos en la ficha del partido")
    data = fetch(date, na, nb, m.get("competition") or "")
    if not data:
        raise ValueError(f"No se encontró {na} – {nb} del {date} en el marcador público")
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / "official.json").write_text(json.dumps(data, ensure_ascii=False, indent=1))
    gl = goals(data)
    return dict(event=data["event"], league=data["league"],
                result={k: sum(1 for g in gl if g["team"] == k) for k in ("A", "B")},
                teams={k: data["teams"][i]["name"] for k, i in data["side"].items()},
                formations={k: data["teams"][i].get("formation") for k, i in data["side"].items()})


# ---------- nombres para los tracks sin puesto ----------
def _span(t):
    xs = t["x"]
    ks = [k for k, v in enumerate(xs) if v is not None]
    return (t["f0"] + ks[0], t["f0"] + ks[-1], ks) if ks else None


def _busy(tracks, name, a, b, skip):
    """¿Ese nombre está ya en otro track a la vez (entre a y b)?"""
    for j, t in enumerate(tracks):
        if j == skip or t.get("pname") != name:
            continue
        sp = _span(t)
        if sp and sp[0] <= b and sp[1] >= a:
            return True
    return False


def link_fragments(tracks: list[dict], fps: float, max_gap_s: float = 3.0, vmax: float = 9.0) -> int:
    """Un jugador que se pierde un momento (tapado, fuera de plano) vuelve con otro track: si un track sin nombre
    empieza cerca (en tiempo y sitio) de donde acabó uno con nombre del mismo equipo, o acaba donde empieza uno con
    nombre, hereda el nombre (si no está ya a la vez en otro). Devuelve cuántos tracks se nombraron."""
    info = {}
    for i, t in enumerate(tracks):
        if t.get("team") not in ("A", "B") or t.get("role") == "referee":
            continue
        sp = _span(t)
        if not sp:
            continue
        a, b, ks = sp
        info[i] = (t["team"], a, b, (t["x"][ks[0]], t["y"][ks[0]]), (t["x"][ks[-1]], t["y"][ks[-1]]))
    n_new, changed = 0, True
    while changed:
        changed = False
        for u, (k, a, b, ps, pe) in info.items():
            if tracks[u].get("pname"):
                continue
            best = None
            for n, (k2, a2, b2, ps2, pe2) in info.items():
                nm = tracks[n].get("pname")
                if not nm or k2 != k or n == u:
                    continue
                for dt_f, d in (((a - b2), np.hypot(ps[0] - pe2[0], ps[1] - pe2[1])),     # n acaba → u empieza
                                ((a2 - b), np.hypot(ps2[0] - pe[0], ps2[1] - pe[1]))):   # u acaba → n empieza
                    dt = dt_f / fps
                    if 0 < dt <= max_gap_s and d <= 2.0 + vmax * dt:
                        sc = d / (2.0 + vmax * dt)
                        if best is None or sc < best[0]:
                            best = (sc, nm)
            if best and not _busy(tracks, best[1], a, b, u):
                src_t = next((tracks[n] for n in info if tracks[n].get("pname") == best[1]
                              and tracks[n].get("pname_src") in ("dorsal", "dorsal-enlace")), None)
                tracks[u]["pname"] = best[1]
                tracks[u]["pname_src"] = "dorsal-enlace" if src_t is not None else "enlace"
                n_new += 1; changed = True
    return n_new


def fill_by_slots(tracks: list[dict], roles: dict, role_of_name: dict, holder_name, step: int = 6,
                  max_m: float = 7.0, min_votes: int = 3, share: float = 0.7) -> int:
    """Tracks sin nombre en fotogramas con compañeros nombrados: la forma del equipo (puestos con su posición relativa,
    roles.json 'rel') se ajusta a los nombrados que se ven (centro, sentido del ataque y lado), y cada track sin
    nombre vota por el puesto libre cuya posición prevista le queda más cerca (a menos de max_m). Con votos de sobra y
    mayoría clara, recibe el nombre de quien ocupaba ese puesto."""
    votes: dict = {}
    for k in ("A", "B"):
        rl = {r["name"]: np.array(r["rel"], float) for r in (roles.get(k) or {}).get("roles", [])}
        if len(rl) < 5:
            continue
        idx = [i for i, t in enumerate(tracks) if t.get("team") == k and t.get("role") == "player"]
        if not idx:
            continue
        f_lo = min(tracks[i]["f0"] for i in idx); f_hi = max(tracks[i]["f0"] + len(tracks[i]["x"]) for i in idx)
        for f in range(f_lo - f_lo % step, f_hi, step):
            vis_named, vis_free = [], []
            for i in idx:
                t = tracks[i]; kk = f - t["f0"]
                if kk < 0 or kk >= len(t["x"]) or t["x"][kk] is None:
                    continue
                p = (t["x"][kk], t["y"][kk])
                nm = t.get("pname")
                if nm and role_of_name.get((k, nm)) in rl:
                    vis_named.append((role_of_name[(k, nm)], p))
                elif not nm:
                    vis_free.append((i, p))
            if len(vis_named) < 3 or not vis_free:
                continue
            best = None
            for sd in (1, -1):
                for sl in (1, -1):
                    M = np.array([[sd, 0], [0, sl]], float)
                    pos = np.array([p for _, p in vis_named], float)
                    rel = np.array([rl[r] @ M for r, _ in vis_named])
                    c = (pos - rel).mean(0)
                    res = float(np.linalg.norm(pos - (c + rel), axis=1).mean())
                    if best is None or res < best[0]:
                        best = (res, M, c)
            res, M, c = best
            if res > 6.0:                                     # la forma no encaja con lo que se ve: no se vota
                continue
            used = {r for r, _ in vis_named}
            free_roles = [r for r in rl if r not in used]
            if not free_roles:
                continue
            exp = np.array([c + rl[r] @ M for r in free_roles])
            P = np.array([p for _, p in vis_free], float)
            cost = np.linalg.norm(P[:, None, :] - exp[None, :, :], axis=-1)
            ri, ci = linear_sum_assignment(cost)
            for a, b in zip(ri, ci):
                if cost[a, b] <= max_m:
                    votes.setdefault(vis_free[a][0], []).append((free_roles[b], f))
    n_new = 0
    for i, vs in votes.items():
        if len(vs) < min_votes:
            continue
        roles_v = [r for r, _ in vs]
        top = max(set(roles_v), key=roles_v.count)
        if roles_v.count(top) / len(roles_v) < share:
            continue
        mid = int(np.median([f for r, f in vs if r == top]))
        nm = holder_name(tracks[i]["team"], top, mid)
        sp = _span(tracks[i])
        if nm and sp and not _busy(tracks, nm, sp[0], sp[1], i):
            tracks[i]["pname"] = nm; tracks[i]["pname_src"] = "forma"
            n_new += 1
    return n_new


def _name_now(t: dict, f: int):
    """Nombre del track en ese fotograma: la lectura de dorsal más cercana si las hay; si no, su nombre."""
    ns = t.get("num_segs")
    if ns:
        k = f - t["f0"]
        best = min(ns, key=lambda s_: 0 if s_[0] <= k <= s_[1] else min(abs(k - s_[0]), abs(k - s_[1])))
        return best[2]
    return t.get("pname")


def resolve_conflicts(tracks: list[dict], local_roles: dict, role_of_name: dict, holder_name, fps: float,
                      step: int = 6, min_seg_s: float = 1.0, visible=None) -> int:
    """Un nombre, un jugador a la vez. Cada track lleva su nombre (pname) en tramos (pseg: [[k0, k1, nombre], ...],
    k relativo a f0). Donde dos tracks a la vista llevan el mismo nombre, se lo queda el que en ese momento ocupa ese
    puesto según la asignación de puestos de ese fotograma (local_roles: track_id → [(frame, puesto)]); el otro pasa
    al nombre de su puesto de ese momento si está libre, o se queda sin nombre en ese tramo. Devuelve los conflictos."""
    n = len(tracks)
    lr = {tid: sorted(v) for tid, v in local_roles.items()}

    def local(tid, f):
        v = lr.get(tid)
        if not v:
            return None
        fr = np.array([a for a, _ in v])
        j = int(np.argmin(np.abs(fr - f)))
        return v[j][1] if abs(fr[j] - f) <= fps else None
    assign = {}                                               # (i, f) → nombre
    conflicts = 0
    by_team: dict = {}
    for i, t in enumerate(tracks):
        if t.get("pname") and t.get("team") in ("A", "B"):
            by_team.setdefault(t["team"], []).append(i)
    for k, idx in by_team.items():
        f_lo = min(tracks[i]["f0"] for i in idx); f_hi = max(tracks[i]["f0"] + len(tracks[i]["x"]) for i in idx)
        for f in range(f_lo - f_lo % step, f_hi, step):
            vis = [i for i in idx if (visible(i, f) if visible else
                                      0 <= f - tracks[i]["f0"] < len(tracks[i]["x"]) and tracks[i]["x"][f - tracks[i]["f0"]] is not None)]
            want: dict = {}
            for i in vis:
                want.setdefault(_name_now(tracks[i], f), []).append(i)
            used = {nm for nm, ii in want.items() if len(ii) == 1}
            for nm, ii in want.items():
                if len(ii) == 1:
                    assign[(ii[0], f)] = nm
                    continue
                conflicts += 1
                role = role_of_name.get((k, nm))
                sure = [i for i in ii if tracks[i].get("pname_src") in ("dorsal", "dorsal-enlace")]
                ok = [i for i in ii if local(tracks[i]["track_id"], f) == role]
                win = (sure[0] if len(sure) == 1 else ok[0] if len(ok) == 1
                       else max(ii, key=lambda i: len(tracks[i]["x"])))
                assign[(win, f)] = nm
                used.add(nm)
                for i in ii:
                    if i == win:
                        continue
                    r2 = local(tracks[i]["track_id"], f)
                    alt = holder_name(k, r2, f) if r2 else None
                    if alt and alt not in used:
                        assign[(i, f)] = alt; used.add(alt)
    # tramos por track (los huecos entre muestras heredan; tramos cortos se funden con el vecino)
    per: dict = {}
    for (i, f), nm in assign.items():
        per.setdefault(i, []).append((f, nm))
    min_k = int(min_seg_s * fps)
    for i, t in enumerate(tracks):
        if not t.get("pname"):
            continue
        v = sorted(per.get(i, []))
        if not v:
            sure_ = 1 if t.get("pname_src") in ("dorsal", "dorsal-enlace") else 0
            t["pseg"] = [[0, len(t["x"]) - 1, t["pname"], sure_]]
            continue
        segs = []
        for f, nm in v:
            kk = f - t["f0"]
            if segs and segs[-1][2] == nm:
                segs[-1][1] = kk
            else:
                segs.append([kk, kk, nm])
        # extender a todo el track: cada tramo hasta el siguiente
        segs[0][0] = 0
        for a, b in zip(segs, segs[1:]):
            a[1] = b[0] - 1
        segs[-1][1] = len(t["x"]) - 1
        # fundir tramos cortos (parpadeo) con el anterior
        out = []
        for sgm in segs:
            if out and (sgm[1] - sgm[0] + 1 < min_k or out[-1][2] == sgm[2]):
                out[-1][1] = sgm[1]
            else:
                out.append(sgm)
        sure_src = t.get("pname_src") in ("dorsal", "dorsal-enlace")
        nums = {s_[2] for s_ in t.get("num_segs") or []}
        for sgm in out:                                       # 4.º campo: confirmado (dorsal) o probable (puesto)
            sgm.append(1 if sgm[2] and (sgm[2] in nums or (sure_src and sgm[2] == t.get("pname"))) else 0)
        t["pseg"] = out
        lens: dict = {}
        for a, b, nm, *_ in out:
            lens[nm] = lens.get(nm, 0) + b - a + 1
        t["pname"] = max(lens, key=lens.get)
    return conflicts


def dedupe_segments(tracks: list[dict], step: int = 2, visible=None) -> int:
    """Último paso: en ningún fotograma dos tracks del mismo equipo con el mismo nombre. Si pasa (tramos que se
    solapan entre muestras), se lo queda el track con el tramo más largo con ese nombre y el otro queda sin nombre
    ahí. Devuelve los fotogramas corregidos."""
    from collections import defaultdict
    names_at: dict = defaultdict(dict)                        # (equipo, f) → {nombre: [(i, largo del tramo)]}
    for i, t in enumerate(tracks):
        for sg in t.get("pseg") or []:
            a, b, nm = sg[0], sg[1], sg[2]
            sure = sg[3] if len(sg) > 3 else 0
            if not nm:
                continue
            for kk in range(a - a % step, b + 1, step):
                if kk < a:
                    continue
                f = t["f0"] + kk
                seen = visible(i, f) if visible else (kk < len(t["x"]) and t["x"][kk] is not None)
                if seen:
                    names_at[(t["team"], f)].setdefault(nm, []).append((i, b - a, sure))
    blank: dict = defaultdict(set)
    fixed = 0
    for (k, f), d in names_at.items():
        for nm, lst in d.items():
            if len(lst) > 1:
                lst.sort(key=lambda x: (-x[2], -x[1]))
                for i, *_ in lst[1:]:
                    blank[i].add(f - tracks[i]["f0"]); fixed += 1
    for i, ks in blank.items():
        t = tracks[i]
        new = []
        for sg in t["pseg"]:
            a, b, nm = sg[0], sg[1], sg[2]
            sure = sg[3] if len(sg) > 3 else 0
            cur = None
            for kk in range(a, b + 1):
                v = None if (kk - kk % step) in ks or kk in ks else nm
                if cur and cur[2] == v:
                    cur[1] = kk
                else:
                    cur = [kk, kk, v, sure if v else 0]; new.append(cur)
        t["pseg"] = new
    return fixed


# ---------- nombres por dorsal (tools/read_numbers.py) ----------
def on_pitch(data: dict, k: str, pid: str, period: int, s: float) -> bool:
    """¿Estaba ese jugador en el campo en ese momento? (titular hasta que lo cambian; suplente desde que entra)."""
    team = data["teams"][data["side"][k]]
    p = next((x for x in team["players"] if x["id"] == pid), None)
    if not p:
        return False
    t_now = (period, s)
    t_in = (0, 0.0) if p["starter"] else None
    t_out = None
    for e in data["events"]:
        if "substitution" in e["kind"] and e["team"] == team["name"] and len(e["athletes"]) >= 2 and e["clock_s"] is not None:
            if e["athletes"][0] == pid:
                t_in = (e["period"], e["clock_s"])
            if e["athletes"][1] == pid:
                t_out = (e["period"], e["clock_s"])
    return t_in is not None and t_now >= t_in and (t_out is None or t_now < t_out)


def number_segments(numbers: dict, data: dict, to_clock) -> dict:
    """{id de ByteTrack: [[f0, f1, nombre, equipo], ...]} con los dorsales leídos. Un dorsal se acepta si hay un
    jugador de ese equipo con ese número en el campo en ese momento (porteros: de cualquiera de los dos)."""
    out: dict = {}
    for key, r in numbers.items():
        if r.get("num") is None:
            continue
        per, s = to_clock(int((r["f0"] + r["f1"]) / 2))
        teams = ("A", "B") if r.get("team") == "G" else (r.get("team"),)
        hit = None
        for k in teams:
            if k not in data.get("side", {}):
                continue
            for p in data["teams"][data["side"][k]]["players"]:
                if p.get("num") == r["num"] and on_pitch(data, k, p["id"], per, s):
                    if r.get("team") == "G" and _rank(p["pos"]) >= 0:
                        continue                              # un portero solo puede ser portero
                    hit = (k, label(p)); break
            if hit:
                break
        if hit:
            out.setdefault(int(r["tid"]), []).append([*_num_span(r), hit[1], hit[0]])
    for v in out.values():
        v.sort()
    return out


def amateur_number_names(numbers: dict, roster: dict | None) -> dict:
    """Sin alineación oficial (fútbol amateur): {id de ByteTrack: [[f0, f1, etiqueta, equipo], ...]} con el dorsal
    leído. Etiqueta: «7 Javi» si el entrenador puso la plantilla (y el 7 está en ella), si no «#7». Con plantilla, un
    dorsal que no está en ella se descarta (lectura dudosa)."""
    out: dict = {}
    for r in numbers.values():
        n, k = r.get("num"), r.get("team")
        if n is None or k not in ("A", "B"):
            continue
        squad = (roster or {}).get(k) or []
        if squad:
            hit = next((e for e in squad if e.get("num") == n), None)
            if not hit:
                continue
            lab = f"{n} {hit.get('name')}".strip()
        else:
            lab = f"#{n}"
        out.setdefault(int(r["tid"]), []).append([*_num_span(r), lab, k])
    for v in out.values():
        v.sort()
    return out


def _num_span(r: dict) -> list:
    """Tramo en que vale un dorsal leído: el que cubren las lecturas que lo dicen (s0-s1) si se guardó; si no, la
    ventana entera (lecturas antiguas)."""
    return [int(r.get("s0", r["f0"])), int(r.get("s1", r["f1"]))]


def limit_amateur_names(tracks: list[dict], fps: float, ext_s: float = 20.0, fill_s: float = 60.0,
                        min_seg_s: float = 1.0) -> int:
    """Fútbol amateur (sin alineación que lo confirme): el nombre de un track solo cerca de donde se leyó su dorsal.
    Un track unido (stitch.py) puede juntar a dos jugadores tras un cruce mal resuelto; extender un dorsal leído en 6 s
    a 9 minutos de track lo propagaría al otro. Seguro (sure=1) dentro de las lecturas y entre dos lecturas del mismo
    dorsal a menos de fill_s; probable (sure=0) hasta ext_s antes y después; sin nombre más allá.
    Usa t["num_segs"] ([[k0, k1, etiqueta], ...], k relativo a f0) y escribe t["pseg"] (si ya hay, la recorta; si no,
    cada fotograma lleva el dorsal de la lectura más cercana). Tramos de menos de min_seg_s, sin nombre (parpadeo).
    Devuelve los tracks con nombre."""
    ext, fill, min_k = int(ext_s * fps), int(fill_s * fps), max(1, int(min_seg_s * fps))
    changed = 0
    for t in tracks:
        ns, ps = t.get("num_segs"), t.get("pseg")
        if not ns:
            continue
        n = len(t["x"]) if "x" in t else max(b for _, b, *_ in (ps or ns)) + 1
        reads = sorted((max(0, int(a)), min(n - 1, int(b)), nm) for a, b, nm in ns if int(b) >= 0 and int(a) < n)
        if not reads:
            continue
        lab = [None] * n
        if ps:
            for a, b, nm, *_ in ps:
                for k in range(max(0, a), min(n, b + 1)):
                    lab[k] = nm
        else:                                                 # el dorsal de la lectura más cercana
            for k in range(n):
                lab[k] = min(reads, key=lambda r: 0 if r[0] <= k <= r[1] else min(abs(k - r[0]), abs(k - r[1])))[2]
        allowed = np.zeros(n, bool); sure = np.zeros(n, bool)
        for a, b, nm in reads:
            allowed[max(0, a - ext): min(n, b + ext + 1)] = True
            sure[a: b + 1] = True
        for (a1, b1, n1), (a2, b2, n2) in zip(reads, reads[1:]):
            if n1 == n2 and 0 < a2 - b1 <= fill:
                allowed[b1: a2 + 1] = True; sure[b1: a2 + 1] = True
        out = []
        for k in range(n):
            nm = lab[k] if allowed[k] else None
            s_ = int(bool(sure[k])) if nm is not None else 0
            if out and out[-1][2] == nm and out[-1][3] == s_:
                out[-1][1] = k
            else:
                out.append([k, k, nm, s_])
        for sg in out:                                         # parpadeos: sin nombre
            if sg[2] is not None and sg[1] - sg[0] + 1 < min_k:
                sg[2], sg[3] = None, 0
        merged = []
        for sg in out:
            if merged and merged[-1][2] == sg[2] and merged[-1][3] == sg[3]:
                merged[-1][1] = sg[1]
            else:
                merged.append(list(sg))
        t["pseg"] = merged
        if any(sg[2] for sg in merged):
            changed += 1
    return changed


def drop_short_segments(tracks: list[dict], fps: float, min_s: float = 1.0) -> int:
    """Quita los nombres de tramos de menos de min_s (restos de dedupe_segments: parpadean). Devuelve los quitados."""
    min_k, n = max(1, int(min_s * fps)), 0
    for t in tracks:
        ps = t.get("pseg")
        if not ps:
            continue
        out = []
        for sg in ps:
            sg = list(sg) + [0] * (4 - len(sg))
            if sg[2] and sg[1] - sg[0] + 1 < min_k:
                sg[2], sg[3] = None, 0; n += 1
            if out and out[-1][2] == sg[2] and out[-1][3] == sg[3]:
                out[-1][1] = sg[1]
            else:
                out.append(sg)
        t["pseg"] = out
    return n
