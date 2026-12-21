"""Resumen automático de un partido analizado: elige las mejores jugadas, las corta con margen, les pone un rótulo y
las une en un vídeo.

Qué cuenta como jugada, de más a menos importante:
  gol (10) · tiro a puerta (6) · tiro fuera (4) · llegada al área (3) · transición hasta el último tercio (3) ·
  presión que recupera (2). Con --tactico entran también los fallos tácticos (salida sin apoyos, línea desalineada…).
Las ventanas que se solapan se unen; se eligen las de más puntuación hasta llenar --duracion y se montan en orden.

Resumen individual (--jugador ETIQUETA): solo jugadas en las que aparece ese jugador (momentos, pases, tiros cercanos).
Depende de que la identidad esté bien: en vídeo amateur se fragmenta si no se ha confirmado en la pizarra.

Uso: .venv/bin/python tools/resumen_auto.py <id> [--duracion 90] [--tactico] [--jugador A07] [--salida resumen.mp4] [--lista]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
FUENTE = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
NOMBRES = {"gol": "¡Gol!", "a_puerta": "Tiro a puerta", "fuera": "Tiro fuera", "llegada_area": "Llegada al área",
           "transicion_ofensiva": "Transición rápida", "presion_inmediata": "Presión tras pérdida",
           "salida_sin_apoyos": "Salida sin apoyos", "linea_desalineada": "Línea desalineada", "sin_presion": "Sin presión al balón"}


def _json(p: Path, clave: str):
    return json.loads(p.read_text()).get(clave, []) if p.exists() else []


def jugadas(out: Path, fps: float, tactico: bool, jugador: str | None) -> list[dict]:
    J = []
    for s in _json(out / "shots.json", "shots"):
        J.append(dict(t0=s["t"] - 6, t1=s["t"] + 3, puntos={"gol": 10, "a_puerta": 6}.get(s["outcome"], 4),
                      tipo=s["outcome"], equipo=s["team"], t=s["t"], jugadores=[]))
    for f in _json(out / "phases.json", "phases"):
        if f["type"] == "llegada_area" or (f["type"] == "transicion_ofensiva" and f.get("outcome") in ("ultimo_tercio", "area")):
            t0, t1 = f["start"] / fps, f["end"] / fps
            J.append(dict(t0=t0 - 2, t1=t1 + 1.5, puntos=3, tipo=f["type"], equipo=f["team"], t=t0, jugadores=[]))
    for m in _json(out / "moments.json", "moments"):
        bueno = m.get("kind") == "acierto"
        if not (bueno or tactico):
            continue
        t0, t1 = m["start"] / fps, m["end"] / fps
        J.append(dict(t0=t0 - 1.5, t1=t1 + 1.5, puntos=2 if bueno else 1.5, tipo=m["type"], equipo=m["team"], t=t0,
                      jugadores=m.get("players", []) + [m.get("extra", {}).get("pierde")]))
    if jugador:
        ev = pd.read_csv(out / "events.csv") if (out / "events.csv").exists() else pd.DataFrame()
        tiempos = ev[(ev.from_label == jugador) | (ev.to_label == jugador)].time_s.tolist() if len(ev) else []
        J = [j for j in J if jugador in j["jugadores"] or any(j["t0"] <= t <= j["t1"] for t in tiempos)]
        for t in tiempos:                              # sus pases, aunque no formen parte de otra jugada
            J.append(dict(t0=t - 2.5, t1=t + 2.5, puntos=1, tipo="pase", equipo=jugador[0], t=t, jugadores=[jugador]))
    return J


def unir(J: list[dict]) -> list[dict]:
    """Ventanas solapadas → una sola, con la puntuación y el tipo de la mejor."""
    J = sorted(J, key=lambda j: j["t0"])
    out = []
    for j in J:
        if out and j["t0"] <= out[-1]["t1"]:
            o = out[-1]; o["t1"] = max(o["t1"], j["t1"])
            if j["puntos"] > o["puntos"]:
                o.update(puntos=j["puntos"], tipo=j["tipo"], equipo=j["equipo"], t=j["t"])
            o["puntos_total"] = o.get("puntos_total", o["puntos"]) + j["puntos"] * 0.25
        else:
            out.append(dict(j))
    return out


def elegir(J: list[dict], duracion: float, fin: float) -> list[dict]:
    for j in J:
        j["t0"], j["t1"] = max(0.0, j["t0"]), min(fin, j["t1"])
    orden = sorted(J, key=lambda j: -(j.get("puntos_total", j["puntos"])))
    sel, tot = [], 0.0
    for j in orden:
        d = j["t1"] - j["t0"]
        if d < 1.5:
            continue
        if tot + d > duracion and sel:
            continue
        sel.append(j); tot += d
    return sorted(sel, key=lambda j: j["t0"])


def rotulo(img: np.ndarray, texto: str, sub: str, alfa: float) -> np.ndarray:
    h, w = img.shape[:2]
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).convert("RGBA")
    capa = Image.new("RGBA", pil.size, (0, 0, 0, 0)); d = ImageDraw.Draw(capa)
    f1, f2 = ImageFont.truetype(FUENTE, int(h * 0.045)), ImageFont.truetype(FUENTE, int(h * 0.028))
    x, y = int(w * 0.03), int(h * 0.82)
    tw = max(d.textlength(texto, font=f1), d.textlength(sub, font=f2))
    d.rounded_rectangle([x - 16, y - 12, x + tw + 20, y + int(h * 0.1)], radius=10, fill=(12, 14, 16, int(200 * alfa)))
    d.text((x, y), texto, font=f1, fill=(255, 255, 255, int(255 * alfa)))
    d.text((x, y + int(h * 0.055)), sub, font=f2, fill=(180, 230, 200, int(255 * alfa)))
    return cv2.cvtColor(np.array(Image.alpha_composite(pil, capa).convert("RGB")), cv2.COLOR_RGB2BGR)


def montar(video: Path, sel: list[dict], salida: Path, fps: float, nombres_eq: dict):
    with tempfile.TemporaryDirectory() as tmp:
        partes = []
        cap = cv2.VideoCapture(str(video))
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        # sin ffprobe: la app solo lleva ffmpeg
        tiene_audio = "Audio:" in subprocess.run(["ffmpeg", "-hide_banner", "-i", str(video)], capture_output=True,
                                                 text=True, errors="replace").stderr
        for k, j in enumerate(sel):
            p = Path(tmp) / f"p{k:03d}.mp4"
            dur = j["t1"] - j["t0"]
            cmd = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", f"{fps}", "-i", "-"]
            if tiene_audio:
                cmd += ["-ss", f"{j['t0']:.3f}", "-t", f"{dur:.3f}", "-i", str(video), "-map", "0:v", "-map", "1:a", "-c:a", "aac", "-ar", "48000", "-ac", "2"]
            cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "21", "-pix_fmt", "yuv420p", "-shortest", str(p)]
            ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(j["t0"] * fps))
            n = int(dur * fps)
            texto = NOMBRES.get(j["tipo"], j["tipo"].replace("_", " ").capitalize())
            sub = f"{nombres_eq.get(j['equipo'], 'Equipo ' + str(j['equipo']))} · minuto {int(j['t'] // 60)}:{int(j['t'] % 60):02d} del vídeo"
            for i in range(n):
                ok, img = cap.read()
                if not ok:
                    break
                tt = i / fps
                alfa = min(1.0, tt / 0.3) * (1.0 if tt < 3.0 else max(0.0, 1 - (tt - 3.0) / 0.4))   # rótulo 3 s al empezar
                if alfa > 0:
                    img = rotulo(img, texto, sub, alfa)
                if i < 6:                                                       # entrada suave desde negro
                    img = (img * (i / 6)).astype(np.uint8)
                ff.stdin.write(img.tobytes())
            ff.stdin.close(); ff.wait()
            partes.append(p)
            print(f"  {k + 1}/{len(sel)} {texto} ({dur:.1f} s)", flush=True)
        lista = Path(tmp) / "lista.txt"; lista.write_text("".join(f"file '{p}'\n" for p in partes))
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(lista), "-c", "copy",
                        "-movflags", "+faststart", str(salida)], check=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("id"); ap.add_argument("--duracion", type=float, default=90)
    ap.add_argument("--tactico", action="store_true"); ap.add_argument("--jugador"); ap.add_argument("--salida", type=Path)
    ap.add_argument("--lista", action="store_true", help="solo enseñar las jugadas elegidas")
    a = ap.parse_args()
    out = ROOT / "output" / a.id
    meta = json.loads((out / "meta.json").read_text()); fps = meta["fps"]
    video = next(p for p in [ROOT / "uploads" / meta["video"], ROOT / "web" / "data" / meta["video"]] if p.exists())
    lu = json.loads((out / "lineups.json").read_text()) if (out / "lineups.json").exists() else {}
    nombres_eq = {k: lu[k]["name"] for k in ("A", "B") if isinstance(lu.get(k), dict) and lu[k].get("name")}
    J = jugadas(out, fps, a.tactico, a.jugador)
    if not J:
        sys.exit("no hay jugadas detectadas en este partido" + (f" para {a.jugador}" if a.jugador else ""))
    sel = elegir(unir(J), a.duracion, meta["seconds"])
    print(f"{len(J)} jugadas candidatas → {len(sel)} elegidas · {sum(j['t1'] - j['t0'] for j in sel):.0f} s")
    for j in sel:
        print(f"  {j['t0']:7.1f}–{j['t1']:7.1f} s · {NOMBRES.get(j['tipo'], j['tipo']):24s} · equipo {j['equipo']} · {j.get('puntos_total', j['puntos']):.1f} pts")
    if a.lista:
        return
    salida = a.salida or out / ("resumen" + (f"_{a.jugador}" if a.jugador else "") + ".mp4")
    montar(video, sel, salida, fps, nombres_eq)
    print(f"→ {salida}")


if __name__ == "__main__":
    main()
