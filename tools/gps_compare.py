"""Comparar Pizarra con el GPS de un jugador (chaleco, reloj, móvil): la verdad del terreno para distancia y velocidad.

El club exporta la sesión del jugador en GPX o TCX (casi todos los relojes y plataformas de chalecos lo permiten) y
Pizarra mide el error en SU Mac. Solo sale un resumen con números (error de distancia y de velocidad punta), sin
posiciones, nombres ni fechas: se puede enviar con el informe anónimo.

Para que la comparación sea justa se miden los mismos segundos: con la hora a la que empezó la grabación
(--inicio HH:MM:SS, hora del reloj del móvil o la cámara), se cuenta la distancia del GPS solo en los segundos en que
Pizarra tenía al jugador con velocidad fiable. Sin la hora, se comparan los metros por minuto de toda la sesión
(aproximado).

Uso: .venv/bin/python tools/gps_compare.py PARTIDO JUGADOR archivo.gpx [--inicio 17:02:30] [--out resultado.json]
     JUGADOR: etiqueta (A07) o nombre puesto en la app (todas sus etiquetas cuentan).
"""
from __future__ import annotations

import argparse
import json
import math
import re
import secrets
import sys
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MAX_KMH = 40.0                         # más rápido que esto es un salto del GPS, no una carrera


def read_gps(path: Path) -> pd.DataFrame:
    """[t (datetime local, sin zona), lat, lon] de un GPX o TCX."""
    root = ET.parse(path).getroot()
    rows = []
    for el in root.iter():
        tag = el.tag.split("}")[-1]
        if tag == "trkpt":                                   # GPX
            lat, lon = float(el.get("lat")), float(el.get("lon"))
            t = next((c.text for c in el if c.tag.split("}")[-1] == "time"), None)
        elif tag == "Trackpoint":                            # TCX
            t = lat = lon = None
            for c in el.iter():
                ct = c.tag.split("}")[-1]
                if ct == "Time":
                    t = c.text
                elif ct == "LatitudeDegrees":
                    lat = float(c.text)
                elif ct == "LongitudeDegrees":
                    lon = float(c.text)
            if lat is None:
                continue
        else:
            continue
        if not t:
            continue
        dt = datetime.fromisoformat(t.strip().replace("Z", "+00:00"))
        if dt.tzinfo is not None:
            dt = dt.astimezone().replace(tzinfo=None)        # a la hora local del Mac
        rows.append((dt, lat, lon))
    if len(rows) < 10:
        raise SystemExit("El archivo no tiene puntos con hora y posición (¿es un GPX o TCX de la sesión?)")
    return pd.DataFrame(rows, columns=["t", "lat", "lon"]).sort_values("t").reset_index(drop=True)


def per_second(g: pd.DataFrame) -> pd.DataFrame:
    """Distancia y velocidad por segundo (filtra saltos del GPS)."""
    lat0 = math.radians(g["lat"].mean())
    x = np.radians(g["lon"].to_numpy()) * 6371000 * math.cos(lat0)
    y = np.radians(g["lat"].to_numpy()) * 6371000
    t = (g["t"] - g["t"].iloc[0]).dt.total_seconds().to_numpy()
    # el ruido del GPS (±0,5 m en cada punto) suma metros que no se corren: posiciones suavizadas (≈ 5 s)
    x = pd.Series(x).rolling(5, center=True, min_periods=1).mean().to_numpy()
    y = pd.Series(y).rolling(5, center=True, min_periods=1).mean().to_numpy()
    step = np.r_[0, np.hypot(np.diff(x), np.diff(y))]
    dt = np.r_[1, np.diff(t)]
    kmh = np.where(dt > 0, step / np.maximum(dt, 1e-6) * 3.6, 0)
    step = np.where(kmh > MAX_KMH, 0, step)
    sec = np.floor(t).astype(int)
    s = pd.DataFrame(dict(sec=sec, d=step)).groupby("sec")["d"].sum()
    s = s.reindex(range(int(sec.max()) + 1), fill_value=0.0)
    v = s.rolling(3, center=True, min_periods=1).mean() * 3.6   # km/h, suavizado como en Pizarra (≈ 1 s)
    return pd.DataFrame(dict(d=s, kmh=v)), g["t"].iloc[0]


def pizarra_player(mid: str, who: str) -> tuple[pd.DataFrame, float, dict]:
    out = ROOT / "output" / mid
    meta = json.loads((out / "meta.json").read_text())
    fps = float(meta["fps"])
    tr = pd.read_csv(out / "tracks.csv", usecols=["frame", "x", "y", "speed_kmh", "estimated", "label"])
    m = next((x for x in json.loads((ROOT / "web" / "data" / "matches.json").read_text()) if x.get("id") == mid), {})
    names = m.get("players") or {}
    labels = {who} | {lab for lab, n in names.items() if n == who}
    p = tr[tr["label"].isin(labels) & ~tr["estimated"].astype(bool)].sort_values("frame").drop_duplicates("frame")
    if p.empty:
        raise SystemExit(f"No hay datos de «{who}» en ese partido (usa la etiqueta, p. ej. A07, o el nombre de la app)")
    ok = p["speed_kmh"].notna()
    medido = ok & (p["frame"].diff() == 1)                   # fotogramas que suman distancia
    step = np.hypot(p["x"].diff(), p["y"].diff()).where(medido, 0).fillna(0)
    p = p.assign(step=step, sec=(p["frame"] / fps).astype(int), ok=ok, medido=medido)
    camera = "tv" if meta.get("broadcast") else "fija" if (meta.get("camera_position") or {}).get("fixed") else "movil"
    return p, fps, dict(camera=camera, pitch_format=(meta.get("profile") or {}).get("format"), labels=len(labels))


def compare(mid: str, who: str, gps_path: Path, start: str | None) -> dict:
    p, fps, info = pizarra_player(mid, who)
    gs, g0 = per_second(read_gps(gps_path))
    off = None
    if start:
        hh, mm, *ss = [int(v) for v in re.findall(r"\d+", start)][:3]
        t0 = g0.replace(hour=hh, minute=mm, second=ss[0] if ss else 0, microsecond=0)
        off = int(round((t0 - g0).total_seconds()))          # segundo del GPS en que empieza el vídeo
        p = p[(p["sec"] + off).between(0, len(gs) - 1)]      # de los dos, solo el rato que cubren ambos
        if p.loc[p["ok"], "sec"].nunique() < 60:
            raise SystemExit("El GPS y el vídeo apenas coinciden en el tiempo: revisa la hora a la que empezó la grabación")
    piz_secs = p.loc[p["ok"], "sec"].unique()
    piz_dist = float(p["step"].sum())
    ok = p[p["ok"]]                                          # la media de 1 s no puede juntar dos ratos distintos
    tops = ok.groupby((ok["frame"].diff() != 1).cumsum())["speed_kmh"].rolling(int(fps), min_periods=int(fps)).mean()
    piz_top = float(tops.max()) if tops.notna().any() else 0.0
    res = dict(kind="gps_eval", report_version=1, report_id=secrets.token_hex(6), created=time.strftime("%Y-%m"),
               camera=info["camera"], pitch_format=info["pitch_format"], seconds_compared=int(len(piz_secs)))
    if start:
        visto = p[p["medido"]].groupby("sec").size() / fps   # parte de cada segundo que midió Pizarra: del GPS cuenta la misma
        gps_dist = float((gs["d"].to_numpy()[visto.index.to_numpy() + off] * visto.clip(upper=1).to_numpy()).sum())
        gps_top = float(gs["kmh"].iloc[piz_secs + off].max())
        res.update(mode="mismos_segundos", distance_m=dict(pizarra=round(piz_dist), gps=round(gps_dist)),
                   distance_error_pct=round(100 * (piz_dist - gps_dist) / max(gps_dist, 1), 1),
                   top_kmh=dict(pizarra=round(piz_top, 1), gps=round(gps_top, 1)),
                   top_error_kmh=round(piz_top - gps_top, 1))
    else:
        moving = gs[gs["kmh"] > 1.0]
        gps_mpm = float(moving["d"].sum() / max(len(moving), 1) * 60)
        piz_mpm = piz_dist / max(len(piz_secs), 1) * 60
        res.update(mode="sesion_completa_aproximado", m_per_min=dict(pizarra=round(piz_mpm), gps=round(gps_mpm)),
                   m_per_min_error_pct=round(100 * (piz_mpm - gps_mpm) / max(gps_mpm, 1), 1),
                   top_kmh=dict(pizarra=round(piz_top, 1), gps=round(float(gs["kmh"].max()), 1)))
    return res


def explain(r: dict) -> str:
    if r["mode"] == "mismos_segundos":
        d = r["distance_m"]
        return (f"En los mismos {r['seconds_compared'] // 60} min: Pizarra {d['pizarra']} m, GPS {d['gps']} m "
                f"(error {r['distance_error_pct']:+.1f} %). Punta: Pizarra {r['top_kmh']['pizarra']} km/h, "
                f"GPS {r['top_kmh']['gps']} km/h.")
    m = r["m_per_min"]
    return (f"Aproximado (sin hora de inicio): Pizarra {m['pizarra']} m/min, GPS {m['gps']} m/min "
            f"(error {r['m_per_min_error_pct']:+.1f} %).")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("match"); ap.add_argument("player"); ap.add_argument("gps", type=Path)
    ap.add_argument("--inicio", default=None, help="hora a la que empezó la grabación, HH:MM:SS")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    r = compare(a.match, a.player, a.gps, a.inicio)
    print(explain(r), file=sys.stderr)
    txt = json.dumps(r, ensure_ascii=False, indent=1)
    (a.out.write_text(txt) if a.out else print(txt))
