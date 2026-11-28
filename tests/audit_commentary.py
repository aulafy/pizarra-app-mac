"""Audita la locución generada: ¿se entiende cada frase y a qué ritmo se dice?

Recorta cada frase de la pista (web/data/<clip>_commentary_en.m4a, según su inicio y duración), la transcribe con
faster-whisper y la compara con el texto previsto. Además mide ritmo (palabras/s), silencios, volumen y reparto.
Salida: output/<clip>/commentary_audit.json y resumen por pantalla.
Uso: .venv-tts/bin/python tests/audit_commentary.py <clip> [--n 0 (todas)]
"""
import argparse
import json
import re
import subprocess
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser(); p.add_argument("clip"); p.add_argument("--n", type=int, default=0)
a = p.parse_args()
from faster_whisper import WhisperModel  # noqa: E402

info = json.loads((ROOT / "web" / "data" / f"{a.clip}_commentary_en.json").read_text())
SR = 16000
pcm = np.frombuffer(subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(ROOT / "web" / "data" / f"{a.clip}_commentary_en.m4a"),
                                             "-f", "f32le", "-ar", str(SR), "-ac", "1", "-"]), dtype="<f4")
off = info.get("offset", 0)
model = WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=6)
_U_ = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
_T_ = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def _num_words(n):
    n = int(n)
    if n < 20:
        return _U_[n]
    if n < 100:
        return _T_[n // 10] + ("" if n % 10 == 0 else " " + _U_[n % 10])
    if n < 1000:
        h, r = divmod(n, 100)
        return ("a hundred" if h == 1 else _U_[h] + " hundred") + ("" if r == 0 else " and " + _num_words(r))
    return str(n)


def spell_numbers(t):
    """'1-0' -> 'one nil', '54' -> 'fifty four', 'meters' -> 'metres' (Whisper escribe cifras y ortografía US)."""
    t = re.sub(r"\b(\d+)-0\b", lambda m: _num_words(m.group(1)) + " nil", t)
    t = re.sub(r"\b\d{1,3}\b", lambda m: _num_words(m.group(0)), t)
    return t.replace("meters", "metres").replace("%", " percent")


HOM = {"one": "won", "center": "centre", "englands": "england", "japans": "japan"}   # homófonos: no son fallos de voz
tok = lambda t: [HOM.get(w, w) for w in re.findall(r"[a-z0-9]+", t.lower().replace("’", "'").replace("-", " ").replace("'s", "s"))]  # noqa: E731
NUM = {"6": "six", "10": "ten", "15": "fifteen", "20": "twenty"}

rows = []
lines = info["lines"] if not a.n else info["lines"][:: max(1, len(info["lines"]) // a.n)][: a.n]
for l in lines:
    s0, s1 = int((l["t"] - off) * SR), int((l["t"] - off + l["dur"]) * SR)
    seg = pcm[max(0, s0 - SR // 10): s1 + SR // 10]
    parts, _ = model.transcribe(seg, language="en", beam_size=3, condition_on_previous_text=False, vad_filter=False)
    heard = spell_numbers(" ".join(x.text.strip() for x in parts))
    want = [NUM.get(w, w) for w in tok(l["text"])]; got = [NUM.get(w, w) for w in tok(heard)]
    score = SequenceMatcher(None, want, got).ratio()
    rms = float(np.sqrt(np.mean(seg ** 2))) if len(seg) else 0.0
    rows.append(dict(t=l["t"], kind=l["kind"], energy=l.get("energy"), text=l["text"], heard=heard, score=round(score, 2),
                     wps=round(len(want) / max(l["dur"], 0.1), 2), dur=l["dur"], rms_db=round(20 * np.log10(rms + 1e-9), 1)))

sc = np.array([r["score"] for r in rows]); wps = np.array([r["wps"] for r in rows])
by_e = {e: dict(n=int(sum(1 for r in rows if r["energy"] == e)),
                score=round(float(np.mean([r["score"] for r in rows if r["energy"] == e] or [np.nan])), 2),
                wps=round(float(np.mean([r["wps"] for r in rows if r["energy"] == e] or [np.nan])), 2),
                rms_db=round(float(np.mean([r["rms_db"] for r in rows if r["energy"] == e] or [np.nan])), 1)) for e in (1, 2, 3)}
talk = sum(l["dur"] for l in info["lines"])
span = info["lines"][-1]["t"] - info["lines"][0]["t"] if info["lines"] else 0
summary = dict(lines=len(rows), intelligibility_mean=round(float(sc.mean()), 3), below_0_7=int((sc < 0.7).sum()),
               wps_mean=round(float(wps.mean()), 2), wps_p90=round(float(np.percentile(wps, 90)), 2),
               talk_share=round(talk / max(span, 1), 3), by_energy=by_e)
out = ROOT / "output" / a.clip / "commentary_audit.json"
out.write_text(json.dumps(dict(summary=summary, worst=sorted(rows, key=lambda r: r["score"])[:25], rows=rows), indent=1, ensure_ascii=False))
print(json.dumps(summary, indent=1))
for r in sorted(rows, key=lambda r: r["score"])[:12]:
    print(f"{r['score']:.2f}  [{r['energy']}] {r['text']!r} → {r['heard']!r}")
