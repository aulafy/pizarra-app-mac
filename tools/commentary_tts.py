"""Pone voz al comentario (output/<clip>/commentary_en.json) en local (MLX) y genera una pista de audio del largo del
partido, sincronizada con el vídeo.

Motores:
  - breeze (solo promoción, nunca en el producto): Breeze TTS 2, voz de locutor diseñada (assets/voice/commentator_ref.wav). Las frases de
    calma clonan la voz (rápido, ~0,75× tiempo real); las de interés y euforia se dirigen con una indicación de
    emoción (~0,45×). Licencia de los pesos: solo investigación / uso no comercial.
  - kokoro (por defecto, apto para vender: Apache 2.0): Kokoro-82M, voz británica fija, ~60× tiempo real (apto para directo); la emoción solo cambia la velocidad.
Si una frase real dura más de lo previsto, la siguiente espera (hasta MAX_SHIFT_S) o se omite: nunca se pisan.
Salida: web/data/<clip>_commentary_en.m4a y web/data/<clip>_commentary_en.json (frases con inicio y duración real,
para subtítulos).
Uso: .venv-tts/bin/python tools/commentary_tts.py <clip> [--engine breeze|kokoro] [--from 0 --to 300]
"""
import argparse
import json
import re
from difflib import SequenceMatcher
import os
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
KOKORO = "mlx-community/Kokoro-82M-bf16"
BREEZE = os.environ.get("BREEZE_MODEL", "")
REF = ROOT / "assets" / "voice" / "commentator_ref.wav"
REF_TEXT = "England keep the ball in midfield... Japan win it back! They break quickly down the left, and now they're into the box!"
# segunda voz: el comentarista (ex futbolista, más grave y pausado)
REF_CO = ROOT / "assets" / "voice" / "cocommentator_ref.wav"
REF_CO_TEXT = ("You can see what England are trying to do. They keep the ball, they move it wide, but Japan are very "
               "compact and hard to break down.")
STYLE = {4: "British football commentator. Excitement rising as the attack builds, quicker and brighter, still clear.",
         5: "British football commentator at a big moment. Stress the arrival. Keep the opening words distinct. "
            "Finish the team name clearly."}
# niveles 1-5 (intensidad de la jugada): 1-3 voz clonada (clara, natural), 4-5 dirigida con la indicación
TTS_CFG = {1: dict(cfg_scale=1, temperature=.7), 2: dict(cfg_scale=1, temperature=.7), 3: dict(cfg_scale=1, temperature=.65),
           4: dict(cfg_scale=3, temperature=.65), 5: dict(cfg_scale=3, temperature=.65)}
TEMPO = {1: 1.0, 2: 1.0, 3: 1.04, 4: 1.08, 5: 1.1}       # algo más rápido cuanto más intensa la jugada
TARGET_RMS_DB = {1: -22.0, 2: -21.0, 3: -20.0, 4: -19.0, 5: -17.5}   # volumen de voz activa por nivel (±3 dB máx.)
RETRY_BELOW, MAX_RETRIES = 0.80, 2              # se repite con otra semilla si Whisper no la entiende
HOMOPHONES = {"one": "won", "center": "centre", "englands": "england", "japans": "japan"}
MAX_SHIFT_S = 2.5

p = argparse.ArgumentParser()
p.add_argument("clip"); p.add_argument("--engine", choices=["breeze", "kokoro"], default="kokoro")
p.add_argument("--voice", default="bm_george", help="voz de Kokoro")
p.add_argument("--from", dest="t0", type=float, default=0.0); p.add_argument("--to", dest="t1", type=float, default=None)
a = p.parse_args()

from mlx_audio.tts.utils import load_model  # noqa: E402
from scipy.signal import resample_poly  # noqa: E402

try:                                                     # Whisper para repetir las frases que no se entienden
    from faster_whisper import WhisperModel
    asr = WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=6)
except Exception:  # noqa: BLE001
    asr = None

src = json.loads((ROOT / "output" / a.clip / "commentary_en.json").read_text())
meta = json.loads((ROOT / "output" / a.clip / "meta.json").read_text())
total = meta["seconds"] if a.t1 is None else min(a.t1, meta["seconds"])
lines = [l for l in src["lines"] if a.t0 <= l["t"] < total]
model = load_model(model_path=BREEZE if a.engine == "breeze" else KOKORO)
sr = model.sample_rate


def level(l):
    """Nivel 1-5 de la frase (guiones antiguos: energía 1-3 → 1, 3, 5)."""
    return l.get("level") or {1: 1, 2: 3, 3: 5}.get(l.get("energy", 1), 1)


def speak(l, seed):
    e = level(l)
    if a.engine == "kokoro":
        gen = model.generate(text=l["text"], voice=a.voice, speed=TEMPO[e] * 1.02, lang_code=lang)
    else:
        co = l.get("speaker") == "co"
        kw = dict(ref_audio=str(REF_CO if co else REF), ref_text=REF_CO_TEXT if co else REF_TEXT, **TTS_CFG[1 if co else e])
        if e >= 4 and not co:
            kw["instruct"] = STYLE[e]
        gen = model.generate(text=l["text"], voice="S0", seed=seed, top_k=40, max_tokens=500, split_pattern=None, **kw)
    chunks = [np.asarray(r.audio, np.float32).reshape(-1) for r in gen]
    audio = np.concatenate(chunks) if chunks else np.zeros(0, np.float32)
    if not np.all(np.isfinite(audio)):
        return np.zeros(0, np.float32)
    if a.engine == "breeze" and TEMPO[e] != 1.0 and len(audio):
        audio = tempo(audio, TEMPO[e])
    return audio


def tempo(audio, factor):
    """Acelera sin cambiar el tono (ffmpeg atempo)."""
    with tempfile.NamedTemporaryFile(suffix=".wav") as i, tempfile.NamedTemporaryFile(suffix=".wav") as o:
        sf.write(i.name, audio, sr)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", i.name, "-filter:a", f"atempo={factor}", o.name], check=True)
        out, _ = sf.read(o.name, dtype="float32")
    return out.astype(np.float32)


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


def norm_tokens(t):
    return [HOMOPHONES.get(w, w) for w in re.findall(r"[a-z0-9]+", t.lower().replace("-", " ").replace("'s", "s"))]


def intelligibility(audio, text):
    if asr is None or not len(audio):
        return 1.0
    x = resample_poly(audio, 16000, sr).astype(np.float32)
    parts, _ = asr.transcribe(x, language="en", beam_size=3, condition_on_previous_text=False)
    heard = spell_numbers(" ".join(p_.text for p_ in parts))
    return SequenceMatcher(None, norm_tokens(text), norm_tokens(heard)).ratio()


def loud(audio, e):
    """Volumen por nivel de emoción (voz activa), corrección limitada a ±3 dB, y fundidos de 5 ms."""
    act = audio[np.abs(audio) > 0.02]
    if len(act):
        rms_db = 20 * np.log10(np.sqrt(np.mean(act ** 2)) + 1e-9)
        audio = audio * 10 ** (np.clip(TARGET_RMS_DB[e] - rms_db, -3, 3) / 20)
    k = min(len(audio) // 2, int(0.005 * sr))
    if k:
        audio[:k] *= np.linspace(0, 1, k); audio[-k:] *= np.linspace(1, 0, k)
    return np.concatenate([np.zeros(int(0.02 * sr), np.float32), audio, np.zeros(int(0.02 * sr), np.float32)])


track = np.zeros(int((total - a.t0) * sr) + sr, np.float32)
out_lines, free_at, t_start, skipped, retries = [], a.t0, time.time(), 0, 0
lang = "b" if a.voice.startswith("b") else "a"
for i, l in enumerate(lines):
    start = max(l["t"], free_at)
    if start - l["t"] > MAX_SHIFT_S:                     # no cabe: se omite antes de gastar tiempo en la voz
        skipped += 1; continue
    best, best_sc = None, -1.0
    for r in range(MAX_RETRIES + 1):
        cand = speak(l, 900 + i + 10000 * r)
        sc = intelligibility(cand, l["text"])
        if sc > best_sc:
            best, best_sc = cand, sc
        if sc >= RETRY_BELOW:
            break
        retries += 1
    audio = best
    if audio is None or not len(audio):
        skipped += 1; continue
    audio = loud(audio, level(l))
    if "cut" in l:                                       # le interrumpe una jugada importante: se corta con fundido
        k_ = int(l["cut"] * sr)
        if k_ < len(audio):
            fade = min(k_, int(0.08 * sr))
            audio = audio[:k_].copy(); audio[-fade:] *= np.linspace(1, 0, fade)
    s0 = int((start - a.t0) * sr)
    seg = audio[: max(0, len(track) - s0)]
    track[s0:s0 + len(seg)] += seg
    dur = len(audio) / sr
    free_at = start + dur + 0.25
    out_lines.append(dict(t=round(start, 2), dur=round(dur, 2), text=l["text"], kind=l["kind"], energy=l.get("energy", 1), level=level(l), asr=round(best_sc, 2),
                          speaker=l.get("speaker", "lead"), cut="cut" in l))
    if i % 50 == 0:
        print(f"{i}/{len(lines)} frases · {time.time() - t_start:.0f} s", flush=True)

peak = float(np.abs(track).max()) or 1.0
if peak > 0.89:
    track = track / peak * 0.89                          # pico máximo -1 dBFS (sin subir lo nivelado)
track = track.astype(np.float32)
suffix = "" if a.t0 == 0 and a.t1 is None else f"_{int(a.t0)}_{int(total)}"
dst = ROOT / "web" / "data" / f"{a.clip}_commentary_en{suffix}.m4a"
with tempfile.NamedTemporaryFile(suffix=".wav") as tmp:
    sf.write(tmp.name, track, sr)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", tmp.name, "-c:a", "aac", "-b:a", "64k", "-ac", "1", str(dst)], check=True)
(ROOT / "web" / "data" / f"{a.clip}_commentary_en{suffix}.json").write_text(
    json.dumps(dict(engine=a.engine, voice=a.voice if a.engine == "kokoro" else "commentator_ref", lang=src.get("lang", "en-GB"), offset=a.t0, lines=out_lines), ensure_ascii=False))
el = time.time() - t_start
print(f"hecho: {len(out_lines)} frases ({skipped} omitidas por no caber, {retries} repeticiones por inteligibilidad) · {el:.0f} s para {total - a.t0:.0f} s de partido "
      f"({(total - a.t0) / el:.1f}× tiempo real) → {dst.name}")
