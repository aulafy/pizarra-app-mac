"""Exportaciones a formatos estándar para usar los datos de Pizarra en otras herramientas.

- Tracking en formato Metrica (CSV, uno por equipo): lo leen kloppy (`metrica.load_tracking_csv`), codeball,
  socceraction y la mayoría de librerías de análisis. Coordenadas normalizadas 0–1 (x de izquierda a derecha, y de
  arriba abajo), una columna por jugador. Como un mismo jugador puede salir en varios tramos, se juntan los tramos con
  el mismo nombre (dorsal o nombre puesto en la app) y del resto se quedan los más largos (hasta 25 por equipo).
- Cortes en XML de Sportscode (ALL_INSTANCES): lo importan Sportscode/Hudl, Nacsport, LongoMatch y otros editores de
  vídeo: momentos tácticos, fases de juego, tiros y goles como cortes etiquetados sobre el vídeo del partido.
Uso: .venv/bin/python tools/exportar.py <id> metrica|sportscode [salida]
"""
from __future__ import annotations

import io
import json
import sys
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MAX_PER_TEAM = 25
MOMENT_NAMES = {'bloque_largo': 'Equipo partido', 'linea_desalineada': 'Línea desalineada', 'hueco_centrales': 'Hueco entre centrales', 'inferioridad_balon': 'Inferioridad junto al balón', 'salida_sin_apoyos': 'Salida sin apoyos', 'ataque_estrecho': 'Ataque estrecho', 'sin_presion': 'Pérdida sin presión', 'repliegue_lento': 'Repliegue lento', 'presion_inmediata': 'Presión tras pérdida'}                                 # mismos títulos que la app (web/assets/common.js)


def _match(mid: str) -> dict:
    return next((m for m in json.loads((ROOT / "web" / "data" / "matches.json").read_text()) if m["id"] == mid), {})


def _team_names(mid: str) -> dict:
    t = (_match(mid).get("teams") or {})
    return {k: (t.get(k) or {}).get("name") or f"Equipo {k}" for k in ("A", "B")}


def metrica(mid: str) -> bytes:
    """ZIP con <id>_Home.csv (equipo A) y <id>_Away.csv (equipo B) en formato Metrica."""
    out = ROOT / "output" / mid
    meta = json.loads((out / "meta.json").read_text())
    fps = float(meta["fps"]); prof = meta.get("profile") or {}
    L, W = float(prof.get("length") or 105.0), float(prof.get("width") or 68.0)
    tr = pd.read_csv(out / "tracks.csv", usecols=["frame", "x", "y", "estimated", "label", "team_label", "role"])
    tr = tr[tr["team_label"].isin(["A", "B"]) & (tr["role"] != "referee")].dropna(subset=["x", "y"])
    ball = pd.read_csv(out / "ball.csv", usecols=["frame", "x", "y"]).dropna().drop_duplicates("frame").set_index("frame")
    # nombre de cada etiqueta: el puesto a mano en la app manda; luego dorsal/nombre del análisis
    names = dict(_match(mid).get("players") or {})
    web = ROOT / "web" / "data" / f"{mid}.json"
    if web.exists():
        for t in json.loads(web.read_text()).get("tracks", []):
            if t.get("pname") and t["label"] not in names:
                names[t["label"]] = t["pname"]
    tr["who"] = tr["label"].map(lambda l: names.get(l, l))
    # el formato Metrica va a 25 fps (kloppy lo da por hecho): se remuestrea tomando el fotograma más cercano
    f_lo, f_hi = int(tr["frame"].min()), int(tr["frame"].max())
    t25 = np.arange(f_lo / fps, f_hi / fps, 1 / 25)
    frames = np.round(t25 * fps).astype(int)                     # fotograma original de cada instante a 25 fps
    zbuf = io.BytesIO(); legend = []
    with zipfile.ZipFile(zbuf, "w", zipfile.ZIP_DEFLATED) as z:
        for team, side in (("A", "Home"), ("B", "Away")):
            g = tr[tr["team_label"] == team]
            keep = g.groupby("who").size().sort_values(ascending=False).index[:MAX_PER_TEAM]
            cols, hdr1, hdr2, hdr3 = {}, ["", "", ""], ["", "", ""], ["Period", "Frame", "Time [s]"]
            used = set()
            for j, who in enumerate(keep, 1):
                p = g[g["who"] == who].drop_duplicates("frame").set_index("frame").sort_index()[["x", "y"]]
                p = p.reindex(np.arange(f_lo, f_hi + 1)).interpolate(limit=1, limit_area="inside").reindex(frames)
                cols[f"Player{j}"] = (p["x"] / L, p["y"] / W)
                import re as _re
                mm = _re.match(r"^#?(\d{1,2})\b", str(who))   # el formato pide dorsal numérico
                num = int(mm.group(1)) if mm and int(mm.group(1)) not in used else 100 + j
                used.add(num); legend.append(f"{side} · dorsal {num} = {who}")
                hdr1 += [side, ""]; hdr2 += [str(num), ""]; hdr3 += [f"Player{j}", ""]
            b = ball.reindex(np.arange(f_lo, f_hi + 1)).interpolate(limit=1, limit_area="inside").reindex(frames)
            hdr1 += ["", ""]; hdr2 += ["", ""]; hdr3 += ["Ball", ""]
            data = {"Period": 1, "Frame": np.arange(1, len(frames) + 1), "Time [s]": np.round(t25, 2)}
            for k, (x, y) in cols.items():
                data[k + "_x"] = np.round(x.to_numpy(), 4); data[k + "_y"] = np.round(y.to_numpy(), 4)
            data["Ball_x"] = np.round((b["x"] / L).to_numpy(), 4); data["Ball_y"] = np.round((b["y"] / W).to_numpy(), 4)
            body = pd.DataFrame(data).to_csv(index=False, header=False, na_rep="NaN")
            head = "\n".join(",".join(h) for h in (hdr1, hdr2, hdr3)) + "\n"
            z.writestr(f"{mid}_{side}.csv", head + body)
        z.writestr("LEEME.txt", f"Pizarra · tracking en formato Metrica (CSV)\nHome = {_team_names(mid)['A']} · Away = "
                   f"{_team_names(mid)['B']}\nCoordenadas 0–1 (campo de {L:g} x {W:g} m). NaN = sin dato (fuera de "
                   "plano o calibración no válida).\nCon kloppy: metrica.load_tracking_csv(home_data=..., away_data=...)\n"
                   "Cifras por jugador en beta: un mismo jugador puede faltar en tramos.\n"
                   "Dorsales ≥ 101: jugadores sin dorsal leído (etiqueta de Pizarra):\n" + "\n".join(legend) + "\n")
    return zbuf.getvalue()


def sportscode(mid: str) -> bytes:
    """XML de Sportscode (ALL_INSTANCES) con momentos tácticos, fases, tiros y goles."""
    out = ROOT / "output" / mid
    meta = json.loads((out / "meta.json").read_text()); fps = float(meta["fps"])
    tn = _team_names(mid)
    inst = []

    def add(start, end, code, labels):
        inst.append((max(0.0, start), max(start + 1.0, end), code, labels))
    if (out / "moments.json").exists():
        for m in json.loads((out / "moments.json").read_text()).get("moments", []):
            add(m["start"] / fps - 2, m["end"] / fps + 2, MOMENT_NAMES.get(m["type"], m["type"].replace("_", " ").capitalize()),
                [("Equipo", tn.get(m.get("team"), m.get("team") or "")), ("Resultado", m.get("kind") or "")])
    if (out / "phases.json").exists():
        for p in json.loads((out / "phases.json").read_text()).get("phases", []):
            if "start" in p and "end" in p:
                add(p["start"] / fps, p["end"] / fps, "Fase: " + {"transicion_ofensiva": "transición ofensiva", "transicion_defensiva": "transición defensiva", "ataque_posicional": "ataque posicional", "defensa_posicional": "defensa posicional"}.get(p["type"], p["type"].replace("_", " ")), [("Equipo", tn.get(p.get("team"), p.get("team") or ""))])
    if (out / "shots.json").exists():
        for s in json.loads((out / "shots.json").read_text()).get("shots", []):
            f = s.get("frame", 0)
            add(f / fps - 6, f / fps + 4, "Gol" if s.get("goal") else "Tiro", [("Equipo", tn.get(s.get("team"), s.get("team") or ""))])
    inst.sort()
    x = ["<?xml version=\"1.0\" encoding=\"utf-8\"?>", "<file>", "<SESSION_INFO><start_time>0</start_time></SESSION_INFO>", "<ALL_INSTANCES>"]
    for k, (a, b, code, labels) in enumerate(inst, 1):
        lab = "".join(f"<label><group>{escape(g)}</group><text>{escape(str(t))}</text></label>" for g, t in labels if t)
        x.append(f"<instance><ID>{k}</ID><start>{a:.2f}</start><end>{b:.2f}</end><code>{escape(code)}</code>{lab}</instance>")
    x.append("</ALL_INSTANCES>")
    codes = sorted({c for _, _, c, _ in inst})
    x.append("<ROWS>" + "".join(f"<row><code>{escape(c)}</code><R>45000</R><G>45000</G><B>45000</B></row>" for c in codes) + "</ROWS>")
    x.append("</file>")
    return "\n".join(x).encode("utf-8")


if __name__ == "__main__":
    mid, kind = sys.argv[1], sys.argv[2]
    data = metrica(mid) if kind == "metrica" else sportscode(mid)
    dest = Path(sys.argv[3]) if len(sys.argv) > 3 else Path(f"{mid}_{kind}.{'zip' if kind == 'metrica' else 'xml'}")
    dest.write_bytes(data); print(dest, len(data), "bytes")
