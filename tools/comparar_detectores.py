"""¿Detecta mejor el detector COCO genérico (PR 2 de pizarra-app-mac) que el nuestro?

Tres opciones con nuestro propio código de detección (mosaico, varias escalas), mismo umbral:
  roboflow  detector de fútbol solo (lo que lleva la edición pública 0.9.x)
  actual    lo que usa hoy el análisis (roboflow + RF-DETR afinado, si está)
  coco      YOLO11m COCO: persona -> jugador, balón -> balón (pesos en --coco)
Con verdad (SoccerTrack v2, cajas de jugador): aciertos y falsos con IoU >= 0,5.
Sin verdad (partidos propios): personas por fotograma y fotogramas con balón, y una hoja de imágenes.
Uso: python tools/comparar_detectores.py --coco ruta/yolo11m.pt [--videos a.mp4 b.mp4] [--soccertrack 117093]
"""
from __future__ import annotations

import argparse
import os
import sys
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analytics import pipeline as P  # noqa: E402
from ultralytics import YOLO  # noqa: E402

# en una copia de trabajo sin modelos, los de la copia principal (solo lectura)
_PRINCIPAL = Path(os.environ.get("PIZARRA_MODELOS_DE", Path.home() / "claude/match-analytics"))
if not P.PLAYER_MODEL.exists():
    P.MODELS = _PRINCIPAL / "models"
    P.PLAYER_MODEL = _PRINCIPAL / "sports/examples/soccer/data/football-player-detection.pt"
    P.RFDETR_WEIGHTS = P.MODELS / "rfdetr_st2.pth"
    P.REID_WEIGHTS = P.MODELS / "reid_st2.pt"
    P.RFDETR_COREML = P.MODELS / "rfdetr_st2_704.mlpackage"

ST = Path(os.environ.get("PIZARRA_SOCCERTRACK", Path.home() / "claude/match-analytics/datasets/soccertrack-v2")) / "mot"


class Coco:
    """Misma interfaz que YOLO de roboflow: devuelve resultados con sus clases (persona -> jugador, balón -> balón)."""
    def __init__(self, w):
        self.m = YOLO(str(w))

    def __call__(self, img, **kw):
        res = self.m(img, classes=[0, 32], **kw)
        for r in res:
            d = r.boxes.data.clone()
            c = d[:, 5].clone()
            d[:, 5] = (c == 0).float() * P.PLAYER + (c == 32).float() * P.BALL
            r.boxes.data = d
            r.names = {P.BALL: "ball", P.GOALKEEPER: "goalkeeper", P.PLAYER: "player", P.REFEREE: "referee"}
        return res


def detectores(coco: Path):
    s0 = P.Settings(backend="torch")
    yolo = YOLO(str(P.PLAYER_MODEL))
    out = {"roboflow": (yolo, replace(s0, persons="yolo"), dict(imgsz=s0.imgsz))}
    sa = P.resolve_detectors(s0)
    if sa.persons != "yolo":
        out["actual"] = (yolo, sa, dict(imgsz=s0.imgsz))
    out["coco"] = (Coco(coco), replace(s0, persons="yolo"), dict(imgsz=s0.imgsz))
    return out


def personas(d) -> np.ndarray:
    m = np.isin(d.class_id, [P.PLAYER, P.GOALKEEPER, P.REFEREE]) & (d.confidence >= 0.3)
    return d.xyxy[m]


def iou(a, b):
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    i = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    ar = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])  # noqa: E731
    return i / (ar(a)[:, None] + ar(b)[None, :] - i + 1e-9)


def casar(pred, gt, thr=0.5) -> int:
    if not len(pred) or not len(gt):
        return 0
    M = iou(pred, gt); n = 0
    while M.size and M.max() >= thr:
        i, j = np.unravel_index(M.argmax(), M.shape); n += 1; M[i, :] = 0; M[:, j] = 0
    return n


def fotogramas(video: str, n: int):
    cap = cv2.VideoCapture(video); N = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    for f in np.linspace(N * 0.05, N * 0.95, n).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(f)); ok, img = cap.read()
        if ok:
            yield int(f), img
    cap.release()


ST1 = Path(os.environ.get("PIZARRA_SOCCERTRACK1", Path.home() / "claude/match-analytics/descargas/soccertrack")) / "wide_view"


def balon_st1(D: dict, clip: str, cada: int) -> None:
    """Balón con verdad (SoccerTrack v1, centro anotado): el balón de más confianza a <= 15 px cuenta como acierto."""
    ann = pd.read_csv(ST1 / "annotations" / f"{clip}.csv", header=[0, 1, 2], index_col=0)
    col = next((c[0], c[1]) for c in ann.columns if "BALL" in (c[0], c[1]))
    cap = cv2.VideoCapture(str(ST1 / "videos" / f"{clip}.mp4"))
    r = {k: [0, 0] for k in D}; n = 0
    for f in range(0, len(ann), cada):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f); ok, img = cap.read()
        row = ann.iloc[f]; l, t, w, h = [row[(*col, k)] for k in ("bb_left", "bb_top", "bb_width", "bb_height")]
        if not ok or pd.isna(l):
            continue
        n += 1; g = np.array([l + w / 2, t + h / 2])
        for k, (det, s, kw) in D.items():
            d = P.detect(det, img, s, kw); b = (d.class_id == P.BALL) & (d.confidence >= 0.3)
            if b.any():
                j = np.argmax(np.where(b, d.confidence, -1)); c = (d.xyxy[j, :2] + d.xyxy[j, 2:]) / 2
                r[k][0 if np.hypot(*(c - g)) <= 15 else 1] += 1
    for k, (ok_, mal) in r.items():
        print(f"Balón SoccerTrack v1 {clip} {k}: acierta {ok_}/{n} ({ok_ / max(n, 1):.0%}) · elige otra cosa {mal}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco", required=True)
    ap.add_argument("--videos", nargs="*", default=[])
    ap.add_argument("--soccertrack", nargs="*", default=[])
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--balon", nargs="*", default=[], help="clips de SoccerTrack v1 con balón anotado")
    ap.add_argument("--hoja", help="carpeta para guardar imágenes de comparación")
    ap.add_argument("--solo", nargs="*", help="solo estas opciones (roboflow, actual, coco)")
    a = ap.parse_args()
    D = detectores(Path(a.coco))
    if a.solo:
        D = {k: v for k, v in D.items() if k in a.solo}
    print("opciones:", list(D), flush=True)
    for clip in a.balon:
        balon_st1(D, clip, 25)
    for mid in a.soccertrack:
        gt = pd.read_csv(ST / f"{mid}.txt", header=None, usecols=range(6), names=["f", "id", "x", "y", "w", "h"])
        tot = {k: [0, 0] for k in D}; g = 0
        for f, img in fotogramas(str(ST / "clips" / f"{mid}.mp4"), a.n):
            G = gt[gt.f == f][["x", "y", "w", "h"]].to_numpy(float); G[:, 2:] += G[:, :2]; g += len(G)
            for k, (det, s, kw) in D.items():
                p = personas(P.detect(det, img, s, kw)); tot[k][0] += casar(p, G); tot[k][1] += len(p)
        for k, (hit, n) in tot.items():
            print(f"SoccerTrack {mid} {k}: aciertos {hit}/{g} ({hit / g:.0%}) · falsos {n - hit} ({(n - hit) / max(n, 1):.0%} de lo detectado)", flush=True)
    for v in a.videos:
        res = {k: [[], 0] for k in D}; nf = 0; hoja = []
        for f, img in fotogramas(v, a.n):
            nf += 1; fila = []
            for k, (det, s, kw) in D.items():
                d = P.detect(det, img, s, kw); p = personas(d)
                res[k][0].append(len(p)); res[k][1] += int(np.any((d.class_id == P.BALL) & (d.confidence >= 0.3)))
                if a.hoja and nf <= 2:
                    im = img.copy()
                    for b in p.astype(int):
                        cv2.rectangle(im, tuple(b[:2]), tuple(b[2:]), (0, 255, 255), 2)
                    cv2.putText(im, f"{k}: {len(p)}", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 4)
                    fila.append(cv2.resize(im, (640, int(640 * im.shape[0] / im.shape[1]))))
            if fila:
                hoja.append(np.hstack(fila))
        nombre = Path(v).stem
        print(nombre, " · ".join(f"{k}: {np.mean(r[0]):.1f} personas/fotograma, balón en {r[1]}/{nf}" for k, r in res.items()), flush=True)
        if a.hoja and hoja:
            Path(a.hoja).mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(Path(a.hoja) / f"{nombre}.jpg"), np.vstack(hoja))


if __name__ == "__main__":
    main()
