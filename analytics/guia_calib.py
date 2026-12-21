"""Ayudas para la calibración guiada (web/calibrar.html).

- ¿Cámara fija? La mediana de muchos fotogramas borra a los jugadores: si la cámara no se mueve, queda nítida
  (mejor fotograma para marcar puntos); si se mueve, sale borrosa. Se compara su nitidez con la de un fotograma.
- Capa de líneas: las líneas blancas detectadas en un fotograma (o en la imagen sin jugadores) como PNG
  transparente en amarillo, para dibujarla encima y para «imantar» los clics a la línea más cercana.

guia(mid) → {fija, fondo?, w, h};  lineas(mid, frame|None) → URL de la capa (frame None = imagen sin jugadores).
Todo se guarda bajo web/data/ y se calcula una sola vez.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from . import fixedcal
from .refine import line_mask, set_line_color

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "web" / "data"


def _video(mid: str) -> Path:
    for p in (DATA / f"{mid}.mp4", ROOT / "uploads" / f"{mid}.mp4"):
        if p.exists():
            return p
    raise FileNotFoundError("vídeo no encontrado")


def _nitidez(img: np.ndarray) -> float:
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h = g.shape[0]
    return float(cv2.Laplacian(g[h // 4:], cv2.CV_64F).var())       # sin el cielo de arriba


def _frame(video: Path, f: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(video)); cap.set(cv2.CAP_PROP_POS_FRAMES, int(f)); ok, img = cap.read(); cap.release()
    if not ok:
        raise FileNotFoundError("fotograma fuera del vídeo")
    return img


def _capa(img: np.ndarray, line_color: str) -> np.ndarray:
    set_line_color(line_color)
    lines, _ = line_mask(img, None, relaxed=True)
    lines = cv2.morphologyEx((lines > 0).astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    # fuera las manchas sueltas: una línea del campo es un trazo largo
    n_cc, lab, st, _ = cv2.connectedComponentsWithStats(lines, connectivity=8)
    keep = np.zeros(n_cc, bool)
    keep[1:] = np.maximum(st[1:, cv2.CC_STAT_WIDTH], st[1:, cv2.CC_STAT_HEIGHT]) >= max(25, img.shape[1] // 60)
    # fuera lo que queda por encima del campo (coches, árboles, gradas, carpas). Ahí la máscara se llena de trazos
    # cortos y densos; las líneas del campo son escasas. Borde de arriba del campo: la última fila de la mitad
    # superior en la que la banda de alrededor tiene más del 6 % de píxeles «de línea». Un trazo cuyo centro queda
    # por encima de ese borde no es una línea del campo.
    raw = keep[lab].astype(np.float32)
    banda = max(9, img.shape[0] // 60)
    dens = cv2.blur(raw.mean(axis=1, keepdims=True), (1, banda)).ravel()
    sup = np.nonzero(dens[: img.shape[0] // 2] > 0.06)[0]
    if len(sup):
        top = int(sup[-1]) + banda
        cy = st[:, cv2.CC_STAT_TOP] + st[:, cv2.CC_STAT_HEIGHT] / 2
        keep &= cy > top
    lines = keep[lab].astype(np.uint8)
    rgba = np.zeros((*lines.shape, 4), np.uint8)
    rgba[lines > 0] = (40, 220, 255, 255)                 # BGR + alfa: amarillo
    return rgba


def guia(mid: str, n: int = 60) -> dict:
    info = DATA / f"{mid}_guia.json"
    if info.exists():
        return json.loads(info.read_text())
    video = _video(mid)
    bg = fixedcal.background(str(video), n=n)
    cap = cv2.VideoCapture(str(video)); total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); cap.release()
    ref = np.median([_nitidez(_frame(video, f)) for f in np.linspace(0, total - 1, 5).astype(int)[1:-1]])
    nb = _nitidez(bg)
    fija = bool(nb >= 0.5 * ref)                          # cámara que se mueve → mediana borrosa
    out = dict(fija=fija, nitidez_fondo=round(nb, 1), nitidez_fotograma=round(float(ref), 1),
               w=int(bg.shape[1]), h=int(bg.shape[0]))
    if fija:
        fondo = DATA / f"{mid}_guia_fondo.jpg"
        cv2.imwrite(str(fondo), bg, [cv2.IMWRITE_JPEG_QUALITY, 88])
        out["fondo"] = f"data/{fondo.name}"
    info.write_text(json.dumps(out))
    return out


def lineas(mid: str, frame: int | None, line_color: str = "white") -> str:
    """URL de la capa de líneas de un fotograma, o de la imagen sin jugadores si frame es None (cámara fija)."""
    nombre = f"{mid}_guia_lineas_{'fondo' if frame is None else int(frame)}.png"
    p = DATA / nombre
    if not p.exists():
        if frame is None:
            g = guia(mid)
            if not g.get("fija"):
                raise FileNotFoundError("la cámara se mueve: no hay imagen sin jugadores")
            img = cv2.imread(str(DATA / Path(g["fondo"]).name))
        else:
            img = _frame(_video(mid), frame)
        cv2.imwrite(str(p), _capa(img, line_color))
    return f"data/{nombre}"


def mejores(mid: str, k: int = 4, muestras: int = 24, line_color: str = "white") -> list[int]:
    """Los k fotogramas (repartidos por el vídeo) con más trazo de línea detectado: los más fáciles de marcar."""
    p = DATA / f"{mid}_guia_mejores.json"
    if p.exists():
        return json.loads(p.read_text())
    video = _video(mid)
    cap = cv2.VideoCapture(str(video)); total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); cap.release()
    cand = np.linspace(0.03 * total, 0.97 * total, muestras).astype(int)
    px = [int((_capa(_frame(video, f), line_color)[..., 3] > 0).sum()) for f in cand]
    orden = np.argsort(px)[::-1]
    elegidos: list[int] = []
    for i in orden:                                       # que no estén pegados: al menos 1/(2k) del vídeo entre ellos
        if all(abs(int(cand[i]) - e) > total / (2 * k) for e in elegidos):
            elegidos.append(int(cand[i]))
        if len(elegidos) == k:
            break
    p.write_text(json.dumps(elegidos))
    return elegidos
