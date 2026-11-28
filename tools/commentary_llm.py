"""Capa de estilo: reescribe cada frase del guion como un locutor británico de verdad, con un modelo de lenguaje
LOCAL (Ollama), sin añadir hechos. Si la reescritura no pasa el control, se queda la frase original.

Control de hechos (cada frase):
  - conserva los equipos, nombres de jugadores y números que había;
  - no añade palabras de jugadas que no estaban (gol, tiro, parada, falta, penalti, tarjeta, córner, fuera de juego,
    palo, larguero…) ni nombres nuevos;
  - longitud ≤ 1,6 × la original + 4 palabras; mismo nivel de emoción ("!" solo en nivel 3).
Uso: .venv/bin/python tools/commentary_llm.py <clip> [--from 0 --to 300] [--model gpt-oss:20b]
Escribe output/<clip>/commentary_en.json con text (nuevo) y text_orig.
"""
import argparse
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

STYLE = """You are a top British TV football commentator (lead commentator or co-commentator as indicated).
Rewrite the LINE so it sounds natural, vivid and broadcast-ready, like live Premier League commentary.
STRICT RULES:
- Keep EVERY fact exactly: team names, player names, numbers, minutes, percentages. Do not add any new fact.
- Do NOT mention shots, goals, saves, fouls, penalties, cards, corners, offsides, posts, chances or the keeper unless the LINE already does.
- Do not invent player names, intentions, emotions of players, crowd reactions or tactics that the LINE does not state.
- Keep roughly the same length (at most {maxw} words). Spoken English, no hashtags, no emojis, no quotes.
- Energy {energy}/3: 1 = calm and conversational, 2 = lively, 3 = excited (may end with "!"). Only energy 3 may use "!".
- Vary the opening; do not start the way the previous lines start.
- Style: short, punchy, spoken. No clichés ("what a…", "breakneck", "relentless"), no exaggeration beyond the energy level,
  no metaphors that change meaning (never "in their hands", never "the ball is free" unless stated).
Examples of the style (not of content):
- "England have it back." -> "Back with England."
- "England are moving forward down the right." -> "England, on the move down the right."
- "Japan have spent four minutes in the England half." -> "Four minutes now that Japan have camped in the England half."
Previous lines (for flow, do not repeat them):
{prev}
Speaker: {speaker}
LINE: {line}
Reply with the rewritten line only."""

EVENT_WORDS = r"\b(goal|goals|scor\w*|shot|shoots|shooting|strike|save|saved|keeper|goalkeeper|foul|penalty|card|yellow|red|corner|offside|post|bar|crossbar|chance|header|volley|net|woodwork|tackle)\b"
NUM_WORDS = r"\b(zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|nil|percent|half|thirds?|quarters?)\b"


def facts_ok(orig: str, new: str, names: set) -> tuple[bool, str]:
    o, n = orig.lower(), new.lower()
    if not new or len(new) > 400 or "\n" in new.strip():
        return False, "formato"
    wo, wn = len(orig.split()), len(new.split())
    if wn > 1.6 * wo + 4:
        return False, "larga"
    for w in set(re.findall(EVENT_WORDS, n)) - set(re.findall(EVENT_WORDS, o)):
        return False, f"añade '{w}'"
    if sorted(re.findall(NUM_WORDS + r"|\d+", o)) != sorted(re.findall(NUM_WORDS + r"|\d+", n)):
        return False, "números"
    for nm in names:                                   # equipos y jugadores que había, siguen; ninguno nuevo
        if (nm.lower() in o) != (nm.lower() in n):
            return False, f"nombre {nm}"
    caps_new = set(re.findall(r"(?<!^)(?<![.!?]\s)\b[A-Z][a-z]{2,}\b", new)) - set(re.findall(r"\b[A-Z][a-z]{2,}\b", orig))
    caps_new -= {"Oh", "And", "What", "Well", "Now", "Here", "There", "So", "Yes", "Look", "Lovely", "Superb"}
    if caps_new:
        return False, f"nombres nuevos {sorted(caps_new)[:2]}"
    return True, ""


JUDGE = """ORIGINAL: {o}
REWRITE: {n}
Does the REWRITE change, add or exaggerate any fact, event, action, intention or claim compared with the ORIGINAL
(for example: pressing instead of being compact, the ball being loose, a new player, a chance, danger, speed or a reaction
that the ORIGINAL does not state)? Wording and tone changes are fine. Answer only YES or NO."""


def clean(t: str) -> str:
    """Puntuación tipográfica → simple (la voz la lee mejor)."""
    t = t.replace("—", ", ").replace("–", ", ").replace("\u2011", "-").replace("\u2010", "-")
    t = t.replace("’", "'").replace("‘", "'").replace("“", "").replace("”", "").replace("…", "...")
    t = re.sub(r"\s+,", ",", re.sub(r"\s{2,}", " ", t)).strip()
    return t


def faithful(model: str, orig: str, new: str) -> bool:
    try:
        r = ask(model, JUDGE.format(o=orig, n=new), 0.0)
    except Exception:  # noqa: BLE001
        return False
    return r.strip().upper().startswith("NO")


def ask(model: str, prompt: str, temp: float = 0.8) -> str:
    # gpt-oss razona antes de responder: con pocos tokens se quedaba sin respuesta. Razonamiento bajo y margen.
    body = json.dumps(dict(model=model, prompt=prompt, stream=False, think="low",
                           options=dict(temperature=temp, num_predict=500))).encode()
    req = urllib.request.Request("http://localhost:11434/api/generate", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        out = json.loads(r.read())["response"].strip()
    out = re.sub(r"^(line|rewritten line)\s*:\s*", "", out, flags=re.I).strip().strip('"').strip("“”")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("clip"); ap.add_argument("--from", dest="t0", type=float, default=0); ap.add_argument("--to", dest="t1", type=float, default=1e9)
    ap.add_argument("--model", default="gpt-oss:20b"); ap.add_argument("--speaker", default="all", choices=["all", "co", "lead"])
    a = ap.parse_args()
    p = ROOT / "output" / a.clip / "commentary_en.json"
    data = json.loads(p.read_text())
    matches = json.loads((ROOT / "web" / "data" / "matches.json").read_text())
    m = next((x for x in matches if x.get("id") == a.clip), {})
    sys.path.insert(0, str(ROOT / "tools"))
    from commentary import EN_NAMES  # noqa: E402
    names = {EN_NAMES.get((m.get("teams", {}).get(k, {}).get("name") or "").lower(), m.get("teams", {}).get(k, {}).get("name") or "")
             for k in "AB"} | {v.split("·")[-1].strip() for v in (m.get("players") or {}).values()}
    names = {n for n in names if n}
    lines, prev, ok_n, fb, t_start = data["lines"], [], 0, {}, time.time()
    for l in lines:
        orig = l.get("text_orig", l["text"])
        if (not (a.t0 <= l["t"] < a.t1) or l["kind"] in ("half_time", "full_time", "kickoff")
                or (a.speaker != "all" and l.get("speaker", "lead") != a.speaker)):
            prev = (prev + [orig])[-3:]; continue
        prompt = STYLE.format(maxw=int(1.4 * len(orig.split()) + 3), energy=l.get("energy", 1),
                              prev="\n".join(f"- {x}" for x in prev) or "- (none)",
                              speaker="co-commentator (former player, analytical)" if l.get("speaker") == "co" else "lead commentator",
                              line=orig)
        new, why = None, ""
        for temp in (0.8, 0.5):
            try:
                cand = ask(a.model, prompt, temp)
            except Exception as e:  # noqa: BLE001
                why = f"error {e}"; break
            cand = clean(cand)
            if l.get("energy", 1) < 3:
                cand = cand.replace("!", ".")
            good, why = facts_ok(orig, cand, names)
            if good and not faithful(a.model, orig, cand):
                good, why = False, "juez"
            if good:
                new = cand; break
        l["text_orig"] = orig
        l["text"] = new or orig
        if new:
            ok_n += 1
        else:
            fb[why.split(" ")[0]] = fb.get(why.split(" ")[0], 0) + 1
        prev = (prev + [l["text"]])[-3:]
    p.write_text(json.dumps(data, indent=1, ensure_ascii=False))
    tot = sum(1 for l in lines if a.t0 <= l["t"] < a.t1)
    print(f"reescritas {ok_n}/{tot} · se quedan como estaban: {fb} · {time.time() - t_start:.0f} s")
