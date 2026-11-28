"""Alineaciones del grafismo de la retransmisión: dorsal, nombre y sitio de cada jugador en el dibujo de su equipo.

Muchas retransmisiones enseñan las alineaciones sobre un campo dibujado (antes del partido, en el descanso o, como Sky
Alemania, en el panel lateral de la imagen encogida). Con el OCR del sistema se leen los textos "dorsal Nombre" y su
posición; el dibujo pone el ataque arriba y la portería abajo, y la izquierda del equipo a la izquierda.

Fotogramas candidatos (pocos, el OCR de una imagen entera es caro):
  - con imagen encogida: el panel fuera de la ventana de juego (analytics/squeeze.window_of);
  - sin césped casi (grafismo a pantalla completa): la imagen entera.
Un grafismo vale si tiene al menos 9 jugadores de un equipo bajo un mismo título (nombre del equipo en mayúsculas).

Después, coach.enrich empareja cada jugador de campo del dibujo con un puesto detectado (asignación húngara de
posiciones normalizadas, como las plantillas de dibujos) y el puesto lleva el nombre: "Extremo derecho · 11 Salah".
"""
from __future__ import annotations

import re
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

PLAYER = re.compile(r"^\s*(\d{1,2})\s+([^\d]{2,30}?)\s*$")
TITLE = re.compile(r"^[A-ZÀ-Ý][A-ZÀ-Ý .'&-]{2,24}$")
STEP_S = 20.0
MAX_OCR = 40


def _grass_share(img: np.ndarray) -> float:
    hsv = cv2.cvtColor(cv2.resize(img, (320, 180)), cv2.COLOR_BGR2HSV)
    return float((cv2.inRange(hsv, (30, 40, 40), (90, 255, 255)) > 0).mean())


def parse(tokens: list) -> list[dict]:
    """Textos del OCR → equipos: [{title, players: [{num, name, x, y}]}] (x, y en píxeles de la imagen leída)."""
    titles = [(t.strip(), b) for t, c, b in tokens if TITLE.match(t.strip()) and not any(ch.isdigit() for ch in t)]
    players = []
    for t, c, b in tokens:
        m = PLAYER.match(t)
        if m:
            players.append(dict(num=int(m.group(1)), name=m.group(2).strip(), x=(b[0] + b[2]) / 2, y=(b[1] + b[3]) / 2))
    teams = []
    for ti, (title, tb) in enumerate(titles):
        # jugadores bajo este título y por encima del siguiente título de la misma columna
        below = [o for o in titles if o[1][1] > tb[1] + 5 and abs((o[1][0] + o[1][2]) / 2 - (tb[0] + tb[2]) / 2) < 200]
        y_end = min([o[1][1] for o in below], default=1e9)
        x_lo, x_hi = tb[0] - 150, tb[2] + 400
        ps = [p for p in players if tb[3] < p["y"] < y_end and x_lo < p["x"] < x_hi]
        if len(ps) >= 9:
            teams.append(dict(title=title, players=ps))
    return teams


def find(videos: list[Path], fps: float) -> dict:
    """Busca un grafismo de alineaciones en los vídeos (el analizado y, si existe, la copia con la imagen encogida)."""
    from .scoreboard import ocr
    from .squeeze import window_of
    best: dict = {}
    n_ocr = 0
    for video in videos:
        if not video.exists():
            continue
        cap = cv2.VideoCapture(str(video))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        step = max(1, int(STEP_S * (cap.get(cv2.CAP_PROP_FPS) or fps)))
        for f in range(0, n, step):
            if n_ocr >= MAX_OCR:
                break
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            ok, img = cap.read()
            if not ok:
                continue
            H, W = img.shape[:2]
            win = window_of(img)
            if win is not None:                               # panel junto a la ventana encogida
                x0, y0, x1, y1 = win
                region = img[:, :x0] if x0 > W * 0.15 else (img[:, x1:] if W - x1 > W * 0.15 else img[y1:])
            elif _grass_share(img) < 0.12:                    # grafismo a pantalla completa
                region = img
            else:
                continue
            big = cv2.resize(region, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            toks = [(t, c, tuple(v / 2 for v in b)) for t, c, b in ocr(big)]
            n_ocr += 1
            teams = parse(toks)
            for t in teams:
                key = t["title"]
                if key not in best or len(t["players"]) > len(best[key]["players"]):
                    best[key] = dict(t, frame=int(f), video=video.name)
            if len(best) >= 2 and all(len(v["players"]) >= 11 for v in best.values()):
                break
        if len(best) >= 2 and all(len(v["players"]) >= 11 for v in best.values()):
            break
    teams = sorted(best.values(), key=lambda t: -len(t["players"]))[:2]
    for t in teams:                                           # posición normalizada: u = izquierda (+), v = ataque (+)
        xs = np.array([p["x"] for p in t["players"]]); ys = np.array([p["y"] for p in t["players"]])
        cx, w = (xs.min() + xs.max()) / 2, max(1.0, (xs.max() - xs.min()) / 2)
        y_lo, y_hi = ys.min(), ys.max()
        for p in t["players"]:
            p["u"] = round(float((cx - p["x"]) / w), 3)
            p["v"] = round(float((y_hi - p["y"]) / max(1.0, y_hi - y_lo)), 3)
        gk = min(t["players"], key=lambda p: p["v"])           # el más retrasado
        for p in t["players"]:
            p["gk"] = p is gk
        # dibujo sobre un campo (jugadores repartidos a lo ancho) o lista en columna (no dice quién juega dónde)
        cols = len({int(round(x / 25.0)) for x in xs})
        t["layout"] = "dibujo" if cols >= 3 and np.ptp(xs) > 0.3 * np.ptp(ys) else "lista"
    return dict(available=bool(teams), teams=teams, ocr_frames=n_ocr)


def abbr_matches(abbr: str, title: str) -> bool:
    """¿La abreviatura del marcador (MCI) corresponde al título del grafismo (MAN CITY)? Letras en orden."""
    a, t = abbr.upper(), re.sub(r"[^A-Z]", "", title.upper())
    i = 0
    for ch in t:
        if i < len(a) and ch == a[i]:
            i += 1
    return i == len(a) and t[:1] == a[:1]


def assign_to_roles(lineup_team: dict, roles: list[dict]) -> dict:
    """{nombre del puesto: "dorsal Nombre"} emparejando el dibujo de la alineación con los puestos detectados."""
    out = [p for p in lineup_team["players"] if not p.get("gk")]
    if len(out) != len(roles) or not roles or lineup_team.get("layout", "dibujo") != "dibujo":
        return {}
    L = np.array([(p["v"], p["u"]) for p in out], float)          # (ataque, izquierda) como rel de los puestos
    R = np.array([r["rel"] for r in roles], float)
    def norm(z):
        lo, hi = z.min(0), z.max(0)
        return (z - (lo + hi) / 2) / np.maximum((hi - lo) / 2, 1e-6)
    cost = ((norm(L)[:, None, :] - norm(R)[None, :, :]) ** 2 * np.array([1.0, 0.7])).sum(-1)
    r, c = linear_sum_assignment(cost)
    return {roles[j]["name"]: f"{out[i]['num']} {out[i]['name']}" for i, j in zip(r, c)}
