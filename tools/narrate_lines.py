"""Voces para un guion de comentario a dos y su pista mezclada.

Motores:
  - breeze (por defecto): Breeze TTS 2 con las dos voces diseñadas del proyecto (assets/voice: locutor y comentarista,
    sin clonar a nadie real). Niveles de emoción 1-5 por frase: 1-3 voz clonada (clara), 4-5 del locutor dirigidas
    con una indicación de emoción; el comentarista siempre clonado. Whisper repite con otra semilla las frases que no
    se entienden. Pesos con licencia de investigación / uso no comercial (demos privadas).
  - kokoro: Kokoro-82M (Apache-2.0), voces fijas; la emoción solo cambia la velocidad.
Colocación: cada frase en su instante; si la anterior se alarga, espera; una frase "hard" entra en su segundo y corta
la anterior con fundido.
Uso: .venv-tts/bin/python tools/narrate_lines.py <script.json> <salida.wav> [--engine breeze|kokoro]"""
import argparse
import json
import os
import re
import subprocess
import tempfile
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import soundfile as sf
from mlx_audio.tts.utils import load_model
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[1]
BREEZE = os.environ.get("BREEZE_MODEL", "")
KOKORO = "mlx-community/Kokoro-82M-bf16"
REF = ROOT / "assets" / "voice" / "commentator_ref.wav"
REF_TEXT = "England keep the ball in midfield... Japan win it back! They break quickly down the left, and now they're into the box!"
REF_CO = ROOT / "assets" / "voice" / "cocommentator_ref.wav"
REF_CO_TEXT = ("You can see what England are trying to do. They keep the ball, they move it wide, but Japan are very "
               "compact and hard to break down.")
STYLE = {4: "British football commentator. Excitement rising as the attack builds, quicker and brighter, still clear.",
         5: "British football commentator at a big moment. Goal! Huge excitement, shouting with joy, but every word "
            "still clear."}
TTS_CFG = {1: dict(cfg_scale=1, temperature=.7), 2: dict(cfg_scale=1, temperature=.7), 3: dict(cfg_scale=1, temperature=.65),
           4: dict(cfg_scale=3, temperature=.65), 5: dict(cfg_scale=3, temperature=.65)}
TEMPO = {1: 1.0, 2: 1.0, 3: 1.04, 4: 1.08, 5: 1.1}
TARGET_RMS_DB = {1: -22.0, 2: -21.0, 3: -20.0, 4: -19.0, 5: -17.0}
RETRY_BELOW, MAX_RETRIES = 0.80, 5

p = argparse.ArgumentParser()
p.add_argument("script"); p.add_argument("out"); p.add_argument("--engine", choices=["breeze", "kokoro"], default=None)
a = p.parse_args()
sc = json.loads(Path(a.script).read_text())
engine = a.engine or sc.get("engine", "breeze")
total = (sc["end_s"] - sc["start_s"]) + sc.get("end_card_s", 0)
model = load_model(model_path=BREEZE if engine == "breeze" else KOKORO)
sr = model.sample_rate
try:
    from faster_whisper import WhisperModel
    asr = WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=6)
except Exception:  # noqa: BLE001
    asr = None


def norm(t):
    t = t.lower().replace("-", " ").replace("haaland", "harland").replace("'", "")
    return re.findall(r"[a-z0-9]+", t)


def heard(audio):
    if asr is None or not len(audio):
        return ""
    x = resample_poly(audio, 16000, sr).astype(np.float32)
    lang = {"e": "es", "f": "fr", "i": "it", "p": "pt"}.get(sc.get("lang", "b"), "en")
    parts, _ = asr.transcribe(x, language=lang, beam_size=3, condition_on_previous_text=False)
    return " ".join(q.text for q in parts)


def tempo(audio, factor):
    with tempfile.NamedTemporaryFile(suffix=".wav") as i, tempfile.NamedTemporaryFile(suffix=".wav") as o:
        sf.write(i.name, audio, sr)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", i.name, "-filter:a", f"atempo={factor}", o.name], check=True)
        out, _ = sf.read(o.name, dtype="float32")
    return out.astype(np.float32)


def speak(ln, seed):
    e = ln.get("level", 2)
    co = ln["who"] == "co"
    if engine == "kokoro":
        gen = model.generate(text=ln["text"], voice=sc["voices"][ln["who"]], speed=ln.get("speed", 1.0),
                             lang_code=sc.get("lang", "b"))                 # b inglés británico, e español
    else:
        kw = dict(ref_audio=str(REF_CO if co else REF), ref_text=REF_CO_TEXT if co else REF_TEXT, **TTS_CFG[1 if co else e])
        if e >= 4 and not co:
            kw["instruct"] = STYLE[e]
        gen = model.generate(text=ln["text"], voice="S0", seed=seed, top_k=40, max_tokens=500, split_pattern=None, **kw)
    parts = [np.asarray(r.audio, np.float32).reshape(-1) for r in gen]
    au = np.concatenate(parts) if parts else np.zeros(0, np.float32)
    if not len(au) or not np.all(np.isfinite(au)):
        return np.zeros(0, np.float32)
    nz = np.nonzero(np.abs(au) > 0.01)[0]
    au = au[max(0, nz[0] - int(0.03 * sr)): nz[-1] + int(0.08 * sr)] if len(nz) else au
    f_ = ln.get("tempo") or (1.0 if co else TEMPO[e])
    if engine == "breeze" and f_ != 1.0:
        au = tempo(au, f_)
    return au


def loud(au, e):
    act = au[np.abs(au) > 0.02]
    if len(act):
        db = 20 * np.log10(np.sqrt(np.mean(act ** 2)) + 1e-9)
        au = au * 10 ** (np.clip(TARGET_RMS_DB[e] - db, -6, 6) / 20)
    k = min(len(au) // 2, int(0.006 * sr))
    if k:
        au[:k] *= np.linspace(0, 1, k); au[-k:] *= np.linspace(1, 0, k)
    return au


track = np.zeros(int((total + 2) * sr), np.float32)
placed, report = [], []
for i, ln in enumerate(sc["lines"]):
    best, best_sc, best_txt = None, -1.0, ""
    for r in range(MAX_RETRIES + 1):
        cand = speak(ln, 700 + i + 10000 * r)
        txt = heard(cand)
        s_ = SequenceMatcher(None, norm(ln["text"]), norm(txt)).ratio() if asr else 1.0
        dur = len(cand) / sr
        if ln.get("max_s") and dur > ln["max_s"]:            # se alarga (pausas, sílabas de más): penaliza
            s_ -= 0.25 * (dur / ln["max_s"] - 1) + 0.1
        if ln.get("must_hear") and ln["must_hear"] not in txt.lower().replace(" ", ""):
            s_ -= 0.3
        if s_ > best_sc:
            best, best_sc, best_txt = cand, s_, txt
        if s_ >= RETRY_BELOW:
            break
    au = loud(best, ln.get("level", 2))
    cursor = placed[-1][1] if placed else 0.0
    if ln.get("hard") and placed and cursor > ln["t"]:
        s0, e0, prev = placed[-1]                          # se corta la frase anterior con fundido
        cut = int((ln["t"] - 0.05 - s0) * sr)
        if cut > 0:
            i0 = int(s0 * sr)
            track[i0 + cut:i0 + len(prev)] = 0
            fade = min(cut, int(0.08 * sr))
            track[i0 + cut - fade:i0 + cut] *= np.linspace(1, 0, fade)
        start = ln["t"]
    else:
        start = max(ln["t"], cursor + 0.15)
    i0 = int(start * sr)
    seg = au[: max(0, len(track) - i0)]
    track[i0:i0 + len(seg)] += seg
    placed.append((start, start + len(au) / sr, au))
    report.append(dict(t=round(start, 2), dur=round(len(au) / sr, 2), who=ln["who"], level=ln.get("level"),
                       asr=round(best_sc, 2), heard=best_txt.strip(), text=ln["text"]))
peak = float(np.abs(track).max()) or 1.0
track = track / peak * 0.89 if peak > 0.89 else track
end = placed[-1][1] if placed else total
if end > total:
    print(f"AVISO: el comentario acaba en {end:.2f} s y el vídeo dura {total:.2f} s")
sf.write(a.out, track[: int(total * sr)], sr)
Path(a.out).with_suffix(".json").write_text(json.dumps(dict(engine=engine, lines=report), indent=1, ensure_ascii=False))
for r in report:
    print(f"{r['t']:5.2f}s +{r['dur']:4.2f}s {r['who']:3s} n{r['level']} asr {r['asr']:.2f}  {r['text']}\n{'':24s}oído: {r['heard']}")
