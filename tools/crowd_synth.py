"""Público sintético para la narración: murmullo de estadio que sigue al partido, "uuuh" en los tiros y ovación en
el gol. Todo generado en local (sin grabaciones de terceros): decenas de voces de Kokoro diciendo cosas de grada,
desfasadas, con el tono algo cambiado, más un fondo de ruido con forma de público y la reverberación de un estadio.

La intensidad del público sale de los datos del partido (web/data/<clip>.json): cercanía del balón a la portería,
contras, llegadas al área, tiros y goles. Mezcla final: público bajo la narración, que baja ~6 dB cuando habla.
Uso: .venv-tts/bin/python tools/crowd_synth.py <clip> --from 1230 --to 1470 [--mix]
Salida: web/data/<clip>_crowd[_a_b].m4a y, con --mix, web/data/<clip>_commentary_crowd[_a_b].m4a
"""
import argparse
import json
import sys
import random
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, fftconvolve, resample_poly, sosfilt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analytics.webdata import load as load_webdata  # noqa: E402
SR = 24000
BANK = ROOT / "output" / "_crowd_bank"
VOICES_A = ["am_adam", "am_echo", "am_eric", "am_fenrir", "am_liam", "am_michael", "am_onyx", "am_puck", "am_santa",
            "af_bella", "af_nicole", "af_sarah", "af_sky", "af_river"]
VOICES_B = ["bm_daniel", "bm_fable", "bm_george", "bm_lewis", "bf_alice", "bf_emma", "bf_isabella", "bf_lily"]
PHRASES = {
    "murmur": ["come on lads", "go on then", "pass it", "keep it", "move it", "get forward", "what's he doing", "push up",
               "away", "man on", "time", "square it", "hold it up", "lovely", "get in there", "unlucky", "go on son",
               "come on ref", "wide wide", "switch it"],
    "shout": ["yes", "go on", "come on", "get in", "yes yes yes", "goal"],
    "ooh": ["ooh", "oooh", "oh no", "ohh"],
}


def build_bank() -> dict:
    """Clips de voces de grada (se generan una vez y se guardan)."""
    BANK.mkdir(parents=True, exist_ok=True)
    have = {p.stem for p in BANK.glob("*.wav")}
    todo = [(v, cat, i, ph) for v in VOICES_A + VOICES_B for cat, lst in PHRASES.items() for i, ph in enumerate(lst)
            if f"{v}_{cat}_{i}" not in have]
    if todo:
        from mlx_audio.tts.utils import load_model
        m = load_model(model_path="mlx-community/Kokoro-82M-bf16")
        for v, cat, i, ph in todo:
            spd = {"murmur": random.uniform(0.95, 1.2), "shout": random.uniform(1.0, 1.15), "ooh": 0.8}[cat]
            chunks = [np.asarray(r.audio, np.float32).reshape(-1)
                      for r in m.generate(text=ph + ("!" if cat == "shout" else ""), voice=v, speed=spd, lang_code=v[0])]
            if chunks:
                sf.write(BANK / f"{v}_{cat}_{i}.wav", np.concatenate(chunks), SR)
    bank = {c: [] for c in PHRASES}
    for p in BANK.glob("*.wav"):
        cat = p.stem.split("_")[2]
        a, _ = sf.read(p, dtype="float32")
        bank[cat].append(a / (np.abs(a).max() + 1e-6))
    return bank


def pitch(a: np.ndarray, semitones: float) -> np.ndarray:
    """Cambia tono (y duración) remuestreando: suficiente para dispersar voces en una multitud."""
    f = 2 ** (semitones / 12)
    up, down = int(round(100 / f)), 100
    return resample_poly(a, up, down).astype(np.float32)


def stadium_ir(rt60=2.6, pre_ms=35) -> np.ndarray:
    n = int(rt60 * SR)
    t = np.arange(n) / SR
    ir = np.random.randn(n) * np.exp(-6.9 * t / rt60)
    ir = sosfilt(butter(2, 4500, "low", fs=SR, output="sos"), ir)
    ir = np.r_[np.zeros(int(pre_ms * SR / 1000)), ir]
    return (ir / np.abs(ir).sum() * 40).astype(np.float32)


def pink(n: int) -> np.ndarray:
    w = np.fft.rfft(np.random.randn(n))
    f = np.fft.rfftfreq(n, 1 / SR); f[0] = 1
    return np.fft.irfft(w / np.sqrt(f), n).astype(np.float32)


def intensity_curve(clip: str, t0: float, t1: float, lines: list) -> tuple:
    """Intensidad del público por décima de segundo (0-1) y momentos de "uuuh" y ovación."""
    d = load_webdata(clip, ROOT)
    fps = d["meta"]["fps"]; L = float((d["meta"].get("profile") or {}).get("length", 105))
    step = 0.1; nt = int((t1 - t0) / step) + 1
    I = np.full(nt, 0.18)
    tracks = d["tracks"]; poss = d["possession"]; ball = d["ball"]
    for j in range(nt):                                  # cercanía del balón a una portería con dueño
        f = int((t0 + j * step) * fps)
        if 0 <= f < len(poss) and poss[f] >= 0 and ball[f] and ball[f][2] is not None:
            x = ball[f][2]
            I[j] += 0.35 * max(0.0, (abs(x - L / 2) - L / 6) / (L / 3))
    def bump(t, amp, dur):
        a = int((t - t0) / step); b = a + int(dur / step)
        if b > 0 and a < nt:
            ramp = np.linspace(amp, amp * 0.3, max(1, b - a))
            I[max(0, a):min(nt, b)] += ramp[max(0, -a):max(0, -a) + (min(nt, b) - max(0, a))]
    for p in d.get("phases", []):
        if p["type"] == "llegada_area":
            bump(p["t"], 0.5, 5)
        elif p["type"] == "transicion_ofensiva":
            bump(p["t"] + 1, 0.35, 5)
    oohs, roars = [], []
    for s in d.get("shots", []):
        te = s["end"] / fps
        if s["outcome"] == "gol":
            roars.append(te); bump(te, 0.9, 25)              # una ovación de gol dura 20-30 s
        else:
            oohs.append(te); bump(te, 0.5, 4)
    # suavizado: sube deprisa (0,6 s) y baja despacio (3 s)
    out = np.zeros_like(I); v = I[0]
    for j, x in enumerate(I):
        k = 1 - np.exp(-step / (0.5 if x > v else 4.0))
        v += (x - v) * k; out[j] = v
    # voz del narrador: el público baja cuando habla
    speech = np.zeros(nt)
    for l in lines:
        a = int((l["t"] - t0) / step); b = a + int(l["dur"] / step)
        speech[max(0, a):max(0, min(nt, b))] = 1
    duck = np.convolve(speech, np.ones(5) / 5, "same")
    return np.clip(out, 0, 1), duck, [t for t in oohs if t0 <= t < t1], [t for t in roars if t0 <= t < t1]


def synth(bank: dict, I: np.ndarray, oohs: list, roars: list, t0: float, dur: float, seed: int = 3) -> np.ndarray:
    rng = random.Random(seed); np.random.seed(seed)
    n = int(dur * SR) + SR * 4
    dry = np.zeros(n, np.float32)
    step = 0.1
    def place(a, at, g):
        s = int(at * SR)
        if s >= n:
            return
        seg = a[: n - s]
        dry[s:s + len(seg)] += g * seg
    # murmullo: nuevas voces cada décima, más cuanto más intenso
    for j, x in enumerate(I):
        lam = (2 + 40 * x * x) * step
        for _ in range(np.random.poisson(lam)):
            a = pitch(rng.choice(bank["murmur"]), rng.uniform(-2.5, 2.0))
            place(a, j * step + rng.uniform(0, step), rng.uniform(0.05, 0.12) * (0.35 + 1.4 * x))
    for t in oohs:                                       # "uuuh": muchas voces casi a la vez
        for _ in range(45):
            a = pitch(rng.choice(bank["ooh"]), rng.uniform(-3, 2))
            place(a, t - t0 + rng.uniform(0, 0.45), rng.uniform(0.1, 0.22))
    for t in roars:                                      # ovación del gol
        for _ in range(140):
            a = pitch(rng.choice(bank["shout"]), rng.uniform(-3, 3))
            place(a, t - t0 + rng.uniform(0, 2.2), rng.uniform(0.12, 0.25))
    # fondo de ruido con forma de público, siguiendo la intensidad
    env = np.repeat(I, int(step * SR))[:n]
    env = np.r_[env, np.full(n - len(env), I[-1])]
    wash = sosfilt(butter(2, [250, 3200], "band", fs=SR, output="sos"), pink(n)).astype(np.float32)
    wash *= 0.35 / (np.std(wash) + 1e-9) * (0.12 + 1.3 * env * env)
    wet = fftconvolve(dry, stadium_ir(), mode="full")[:n].astype(np.float32)
    mix = 0.35 * dry + 1.0 * wet + 0.12 * wash
    mix = sosfilt(butter(2, [140, 6000], "band", fs=SR, output="sos"), mix).astype(np.float32)
    return mix[: int(dur * SR)]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("clip"); ap.add_argument("--from", dest="t0", type=float, default=0.0)
    ap.add_argument("--to", dest="t1", type=float, required=True); ap.add_argument("--mix", action="store_true")
    ap.add_argument("--base-db", type=float, default=-34.0, help="nivel del murmullo típico (dBFS); la voz ronda -22")
    a = ap.parse_args()
    suf = f"_{int(a.t0)}_{int(a.t1)}"
    cj = ROOT / "web" / "data" / f"{a.clip}_commentary_en{suf}.json"
    lines = json.loads(cj.read_text())["lines"] if cj.exists() else []
    bank = build_bank()
    I, duck, oohs, roars = intensity_curve(a.clip, a.t0, a.t1, lines)
    crowd = synth(bank, I, oohs, roars, a.t0, a.t1 - a.t0)
    # nivel: el murmullo típico (mediana) a --base-db; los picos (gol) los contiene el limitador de la mezcla
    win = SR
    rms = np.array([np.sqrt(np.mean(crowd[i:i + win] ** 2)) for i in range(0, len(crowd) - win, win)]) + 1e-9
    crowd *= 10 ** (a.base_db / 20) / np.median(rms)
    g = np.repeat(1 - 0.5 * duck, int(0.1 * SR))[: len(crowd)]
    g = np.r_[g, np.ones(len(crowd) - len(g))]
    crowd = np.clip(crowd * g, -1, 1).astype(np.float32)
    out = ROOT / "web" / "data" / f"{a.clip}_crowd{suf}.m4a"
    with tempfile.NamedTemporaryFile(suffix=".wav") as tmp:
        sf.write(tmp.name, crowd, SR)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", tmp.name, "-c:a", "aac", "-b:a", "96k", str(out)], check=True)
        if a.mix:
            voice = ROOT / "web" / "data" / f"{a.clip}_commentary_en{suf}.m4a"
            mixed = ROOT / "web" / "data" / f"{a.clip}_commentary_crowd{suf}.m4a"
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(voice), "-i", tmp.name, "-filter_complex",
                            "[0:a][1:a]amix=inputs=2:duration=longest:normalize=0,alimiter=limit=0.95[a]", "-map", "[a]",
                            "-c:a", "aac", "-b:a", "128k", str(mixed)], check=True)
    print(f"público: {out.name} · uuuh {len(oohs)} · ovaciones {len(roars)} · intensidad media {I.mean():.2f}")
