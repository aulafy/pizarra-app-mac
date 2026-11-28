"""Contexto del partido: lo que no se ve en el vídeo pero un narrador usa (competición, clasificación, racha,
historial entre los dos equipos, notas de jugadores…).

Se guarda en la ficha del partido (web/data/matches.json → match["context"]) y lo puede rellenar el entrenador
en la web, importarse de un fichero (tools/context_import.py) o, en el futuro, llegar de un proveedor de datos.
Todo es OPCIONAL: el narrador solo usa lo que esté y nunca lo inventa.

Formato (claves en inglés para poder importar de proveedores; textos libres en cualquier idioma, el narrador
solo dice en voz alta los campos estructurados y las notas marcadas como `say`):

{
  "competition": "Premier League",          # nombre de la competición
  "round": "Matchday 12",                   # jornada / ronda
  "stakes": "Top of the table at stake",    # qué se juegan (frase corta en inglés, se dice tal cual)
  "venue": "Wembley",
  "teams": {
    "A": {"position": 3, "points": 24, "played": 11, "form": "WWDLW",   # racha: el partido más reciente primero
          "season": {"goals_for": 21, "goals_against": 9},
          "note": "Unbeaten at home this season"},          # nota en inglés, se dice tal cual
    "B": {...}
  },
  "head_to_head": {"A_wins": 4, "draws": 2, "B_wins": 1,
                   "last": "England won 2-1 at Wembley in 2023"},   # frase en inglés, se dice tal cual
  "players": {"A07": {"note": "Twelve goals this season"}},         # por etiqueta del jugador (con nombre en la plantilla)
  "notes": [{"text": "First meeting since the World Cup", "say": true}],
  "source": "manual"                        # manual | fichero | proveedor (para saber de dónde viene)
}
"""
from __future__ import annotations

import re

FORM_RE = re.compile(r"^[WDL]{1,10}$")
TEXT_MAX = 140


def _int(v, lo=0, hi=10_000):
    try:
        v = int(v)
    except (TypeError, ValueError):
        return None
    return v if lo <= v <= hi else None


def _text(v):
    if not isinstance(v, str):
        return None
    v = " ".join(v.split())
    return v[:TEXT_MAX] or None


def normalize(ctx: dict | None) -> dict:
    """Limpia y valida: descarta lo que no encaja (no rompe nada si el fichero viene a medias)."""
    ctx = ctx if isinstance(ctx, dict) else {}
    out = {k: _text(ctx.get(k)) for k in ("competition", "round", "stakes", "venue", "source")}
    teams = {}
    for k in "AB":
        t = (ctx.get("teams") or {}).get(k) or {}
        form = (t.get("form") or "").upper().replace(" ", "")
        season = t.get("season") or {}
        teams[k] = {
            "position": _int(t.get("position"), 1, 100), "points": _int(t.get("points"), 0, 500),
            "played": _int(t.get("played"), 0, 100), "form": form if FORM_RE.match(form) else None,
            "season": {"goals_for": _int(season.get("goals_for"), 0, 500),
                       "goals_against": _int(season.get("goals_against"), 0, 500)},
            "note": _text(t.get("note")),
        }
    out["teams"] = teams
    h = ctx.get("head_to_head") or {}
    out["head_to_head"] = {"A_wins": _int(h.get("A_wins"), 0, 1000), "draws": _int(h.get("draws"), 0, 1000),
                           "B_wins": _int(h.get("B_wins"), 0, 1000), "last": _text(h.get("last"))}
    out["players"] = {str(lab): {"note": _text((p or {}).get("note"))}
                      for lab, p in (ctx.get("players") or {}).items() if _text((p or {}).get("note"))}
    out["notes"] = [{"text": _text(n.get("text")), "say": bool(n.get("say"))}
                    for n in (ctx.get("notes") or []) if isinstance(n, dict) and _text(n.get("text"))]
    return out


def is_empty(ctx: dict) -> bool:
    ctx = normalize(ctx)
    flat = [ctx.get(k) for k in ("competition", "round", "stakes", "venue")]
    for t in ctx["teams"].values():
        flat += [t["position"], t["points"], t["form"], t["note"], t["season"]["goals_for"]]
    flat += list(ctx["head_to_head"].values()) + [ctx["players"], ctx["notes"]]
    return not any(flat)


def form_words(form: str) -> str | None:
    """'WWDLW' → 'three wins, a draw and a defeat in their last five'."""
    if not form:
        return None
    from collections import Counter
    c = Counter(form)
    nums = "zero one two three four five six seven eight nine ten".split()
    parts = []
    for ch, one, many in (("W", "a win", "wins"), ("D", "a draw", "draws"), ("L", "a defeat", "defeats")):
        if c[ch]:
            parts.append(one if c[ch] == 1 else f"{nums[c[ch]]} {many}")
    if not parts:
        return None
    s = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]
    return f"{s} in their last {nums[len(form)]}"


def streak_words(form: str) -> str | None:
    """Racha actual al principio de la cadena (el partido más reciente primero)."""
    if not form or len(form) < 3:
        return None
    ch = form[0]; n = len(form) - len(form.lstrip(ch))
    if n < 3:
        return None
    nums = "zero one two three four five six seven eight nine ten".split()
    return {"W": f"{nums[n]} wins in a row", "L": f"{nums[n]} defeats in a row", "D": f"{nums[n]} draws in a row"}[ch]
