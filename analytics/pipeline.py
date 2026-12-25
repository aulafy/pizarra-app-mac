"""Etapa 1: vídeo -> detecciones por frame con ID, rol, voto de equipo y posición en metros.

Mejoras sobre el ejemplo de roboflow/sports:
- El equipo se calcula con SigLIP solo las primeras N veces que aparece cada track
  (no en cada frame) -> de ~800 ms/frame a casi nada.
- Homografía robusta: confianza mínima por keypoint, RANSAC, rechazo de
  configuraciones degeneradas (p. ej. solo puntos de la línea de medio campo) y
  suavizado temporal. Si un frame no da una homografía fiable se reutiliza la anterior.
- Detección de cortes de cámara: se reinician tracker y homografía.
- Campo real de 105 x 68 m (el config original usa 120 x 70).
"""
from __future__ import annotations
import os
import sys

import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import supervision as sv
from tqdm import tqdm
from ultralytics import YOLO

from sports.common.team import TeamClassifier
from sports.configs.soccer import SoccerPitchConfiguration

# modelos: primero la carpeta models/ (descarga manual, docs MODELOS.md); si no, donde los deja la instalación
MODELS = Path(__file__).resolve().parent.parent / "models"
DATA = Path(__file__).resolve().parent.parent / "sports" / "examples" / "soccer" / "data"
PLAYER_MODEL = next((p for p in (MODELS / "football-player-detection.pt", DATA / "football-player-detection.pt") if p.exists()),
                    DATA / "football-player-detection.pt")
PITCH_MODEL = next((p for p in (MODELS / "football-pitch-detection.pt", DATA / "football-pitch-detection.pt") if p.exists()),
                   DATA / "football-pitch-detection.pt")
SIGLIP_LOCAL = MODELS / "siglip-base-patch16-224"            # si está, el clasificador de equipos no descarga nada
if SIGLIP_LOCAL.exists():
    import sports.common.team as _team_mod
    _team_mod.SIGLIP_MODEL_PATH = str(SIGLIP_LOCAL)

BALL, GOALKEEPER, PLAYER, REFEREE = 0, 1, 2, 3
TRACK_LOW_CONF = 0.1      # detecciones de persona que llegan al seguimiento (las < person_conf solo continúan tracks)
ROLE_NAMES = {GOALKEEPER: "goalkeeper", PLAYER: "player", REFEREE: "referee"}

from .profile import DEFAULT as DEFAULT_PITCH, Pitch  # noqa: E402

PITCH_LENGTH, PITCH_WIDTH = 105.0, 68.0
# Medidas reglamentarias (el config original usa un área de 20,15 m de fondo; la real mide 16,5 x 40,32).
# Valores por defecto (fútbol 11): cada partido puede traer su propio perfil (analytics/profile.py).
CONFIG = SoccerPitchConfiguration(length=int(PITCH_LENGTH * 100), width=int(PITCH_WIDTH * 100),
                                  penalty_box_length=1650, penalty_box_width=4032)
VERTICES_M = np.array(CONFIG.vertices, dtype=np.float32) / 100.0


def vertices_for(pitch) -> np.ndarray:
    """Puntos de la plantilla del campo (m) para un perfil de partido."""
    from .profile import sports_config
    return np.array(sports_config(pitch).vertices, dtype=np.float32) / 100.0


@dataclass
class Settings:
    device: str = "mps"
    imgsz: int = 1024
    half: bool = True
    det_conf: float = 0.1          # bajo para no perder el balón; personas se filtran después
    person_conf: float = 0.3
    kp_conf: float = 0.5
    team_votes: int = 9            # nº de crops por track que se clasifican con SigLIP
    fit_stride: int = 30           # frames entre muestras para entrenar el clasificador de equipo
    off_pitch_margin: float = 3.0  # m; fuera de esto = público/banquillo
    cut_threshold: float = 0.6     # correlación de histograma por debajo = corte de cámara
    max_frames: int | None = None
    backend: str = "auto"          # "coreml" (Neural Engine, ~2,5x más rápido en M4), "torch" o "auto"
    pitch_every: int = 1           # puntos del campo cada N fotogramas analizados (la homografía se suaviza entre medias)
    frame_stride: int = 1          # analizar 1 de cada N fotogramas (2 = 12,5/s en vídeo de 25; las métricas interpolan)
    fit_max_frames: int = 240      # fotogramas como mucho para entrenar el clasificador de equipos
    pitch: Pitch = DEFAULT_PITCH   # perfil del partido: medidas, formato, categoría (analytics/profile.py)
    tiles: str = "auto"            # detección en mosaico: auto (panorámico o imagen grande), on, off
    cmc: bool = True               # compensar el movimiento de cámara en el seguimiento (analytics/cmc.py)
    persons: str = "auto"          # cajas de persona: "rfdetr" (RF-DETR afinado, Apache 2.0), "yolo" o "auto" (rfdetr si está)
    reid: str = "auto"             # seguimiento con huella de apariencia (models/reid_st2.pt): "on", "off" o "auto" (si está)
    comprobar_encuadre: bool = False   # parar antes de empezar si el plano es demasiado cercano (analytics/encuadre.py)
    cortes: tuple = ()             # fotogramas donde empieza otro archivo (analytics/partes.py): corte seguro
    live: str | None = None        # partido cuya vista en directo se va guardando (analytics/directo.py)
    multiscale: str = "auto"       # con mosaico, también el fotograma entero (jugadores cerca de la cámara): auto, on, off


class PitchHomography:
    """Homografía imagen -> campo (metros) robusta y suavizada."""

    def __init__(self, kp_conf: float, alpha: float = 0.4, max_age: int = 50, pitch=None):
        self.kp_conf = kp_conf
        self.vertices = vertices_for(pitch) if pitch is not None else VERTICES_M
        self.L, self.W = (pitch.length, pitch.width) if pitch is not None else (PITCH_LENGTH, PITCH_WIDTH)
        self.alpha = alpha
        self.max_age = max_age
        self.H: np.ndarray | None = None
        self.age = 0
        self.n_points = 0
        self.raw: np.ndarray | None = None

    def reset(self) -> None:
        self.H, self.age, self.raw = None, 0, None

    def _estimate(self, xy: np.ndarray, conf: np.ndarray, frame_wh) -> np.ndarray | None:
        mask = (conf > self.kp_conf) & (xy[:, 0] > 1) & (xy[:, 1] > 1)
        if mask.sum() < 4:
            return None
        src, dst = xy[mask].astype(np.float32), self.vertices[mask]
        # Degenerado: puntos casi colineales en el campo (p. ej. solo la línea central).
        hull = cv2.convexHull(dst.reshape(-1, 1, 2))
        if cv2.contourArea(hull) < 150.0:
            return None
        H, inliers = cv2.findHomography(src, dst, cv2.RANSAC, ransacReprojThreshold=1.0)
        if H is None or inliers is None or inliers.sum() < 4:
            return None
        H = H / H[2, 2]
        # Cordura: el centro y la parte inferior de la imagen deben caer cerca del campo.
        w, h = frame_wh
        probe = np.array([[[w / 2, h / 2]], [[w / 2, h * 0.95]]], dtype=np.float32)
        p = cv2.perspectiveTransform(probe, H).reshape(-1, 2)
        if not np.all((p[:, 0] > -20) & (p[:, 0] < self.L + 20) & (p[:, 1] > -20) & (p[:, 1] < self.W + 20)):
            return None
        self.n_points = int(inliers.sum())
        return H

    def update(self, xy: np.ndarray, conf: np.ndarray, frame_wh) -> np.ndarray | None:
        H = self._estimate(xy, conf, frame_wh)
        self.raw = H
        if H is None:
            self.age += 1
            if self.age > self.max_age:
                self.H = None
            return self.H
        self.H = H if self.H is None else self.alpha * H + (1 - self.alpha) * self.H
        self.age = 0
        return self.H


def to_pitch(H: np.ndarray | None, pts: np.ndarray) -> np.ndarray:
    if H is None or len(pts) == 0:
        return np.full((len(pts), 2), np.nan, dtype=np.float32)
    return cv2.perspectiveTransform(pts.reshape(-1, 1, 2).astype(np.float32), H).reshape(-1, 2)


def frame_hist(frame: np.ndarray) -> np.ndarray:
    small = cv2.resize(frame, (160, 90))
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1], None, [32, 32], [0, 180, 0, 256])
    return cv2.normalize(h, h).flatten()


def crops_of(frame: np.ndarray, xyxy: np.ndarray) -> list[np.ndarray]:
    h, w = frame.shape[:2]                                  # nunca un recorte vacío: tiraría el análisis entero
    out = []
    for x1, y1, x2, y2 in np.asarray(xyxy, float).reshape(-1, 4):
        a, b = int(min(max(round(x1), 0), w - 1)), int(min(max(round(y1), 0), h - 1))
        out.append(frame[b:max(b + 1, min(int(round(y2)), h)), a:max(a + 1, min(int(round(x2)), w))])
    return out


COREML_DIR = next((d for d in (Path(__file__).resolve().parents[1] / "models", Path(__file__).resolve().parents[1] / "models_coreml")
                   if (d / "player_1024.mlpackage").exists()), Path(__file__).resolve().parents[1] / "models_coreml")


def load_models(s: Settings):
    """(detector, puntos del campo, kwargs del detector, kwargs del campo, backend usado).
    Core ML usa el Neural Engine del Mac: mismas detecciones que PyTorch, 2,4-2,8 veces más rápido (medido en M4)."""
    det_ml, pitch_ml = COREML_DIR / f"player_{s.imgsz}.mlpackage", COREML_DIR / "pitch_640.mlpackage"
    use_ml = s.backend == "coreml" or (s.backend == "auto" and det_ml.exists() and pitch_ml.exists())
    if use_ml:
        return (YOLO(str(det_ml), task="detect"), YOLO(str(pitch_ml), task="pose"),
                dict(imgsz=s.imgsz), dict(imgsz=640), "coreml")
    return (YOLO(str(PLAYER_MODEL)).to(s.device), YOLO(str(PITCH_MODEL)).to(s.device),
            dict(imgsz=s.imgsz, half=s.half), dict(half=s.half), "torch")


def use_tiles(width: int, height: int, s) -> bool:
    """Mosaico cuando encoger la imagen al tamaño del detector dejaría a los jugadores diminutos.
    Medido en SoccerTrack (panorámico 6500x1000, jugadores de ~32 px): fotograma entero recall 22 %,
    mosaico a resolución nativa 99 %."""
    if s.tiles == "on":
        return True
    if s.tiles == "off":
        return False
    # 1080p amateur: jugadores lejanos de 30-60 px; en mosaico se detectan más (Las Palmas C: 16 → 19 personas y
    # aparece el balón) a costa de ~2x tiempo de proceso
    return width / max(1, height) > 2.2 or width > 1.5 * s.imgsz


def tile_offsets(length: int, tile: int, step: int) -> list[int]:
    """Posiciones de teselas que cubren ambos extremos, también en imágenes verticales."""
    if length <= 0 or tile <= 0 or step <= 0 or step > tile:
        raise ValueError("dimensiones y paso deben ser positivos, con paso no mayor que tesela")
    last = max(0, length - tile)
    return list(range(0, last, step)) + [last]


_POOL = None


def _pool():
    global _POOL
    if _POOL is None:
        from concurrent.futures import ThreadPoolExecutor
        _POOL = ThreadPoolExecutor(max_workers=3)
    return _POOL


_POOL_RF = None


def _pool_rf():
    global _POOL_RF
    if _POOL_RF is None:
        from concurrent.futures import ThreadPoolExecutor
        _POOL_RF = ThreadPoolExecutor(max_workers=2)       # aparte del otro: quien espera aquí ya ocupa uno de aquel
    return _POOL_RF


def detect(det, frame, s, det_kw, tile_size: int | None = None) -> "sv.Detections":
    if getattr(s, "persons", "yolo") == "rfdetr":   # "auto" se concreta antes con resolve_detectors
        # RF-DETR en otro hilo mientras YOLO trabaja: torch suelta el GIL en la GPU y se solapan las partes de CPU
        rf = _pool().submit(detect_rfdetr, frame, s.det_conf)
        d = _detect_yolo(det, frame, s, det_kw, tile_size)
        return fuse_persons(d, rf.result())
    return _detect_yolo(det, frame, s, det_kw, tile_size)


_YOLO_BATCH = True


def _detect_yolo(det, frame, s, det_kw, tile_size: int | None = None) -> "sv.Detections":
    h, w = frame.shape[:2]
    if not use_tiles(w, h, s):
        return sv.Detections.from_ultralytics(det(frame, conf=s.det_conf, verbose=False, **det_kw)[0])
    tile = tile_size if tile_size is not None else min(max(h, s.imgsz), int(1.25 * s.imgsz))
    if tile < 2:
        raise ValueError("la tesela debe tener al menos 2 píxeles")
    step = int(tile * 0.8)                                # 20 % de solape: nadie queda partido en dos
    parts = []
    org = [(x0, y0) for y0 in tile_offsets(h, tile, step) for x0 in tile_offsets(w, tile, step)]
    # todas las teselas en una sola llamada (lote): mismo resultado, la GPU no espera entre tesela y tesela
    crops = [frame[y0:y0 + tile, x0:x0 + tile] for x0, y0 in org]
    global _YOLO_BATCH
    res = None
    if _YOLO_BATCH:
        try:
            res = det(crops, conf=s.det_conf, verbose=False, **det_kw)
        except Exception:  # noqa: BLE001  (modelos exportados con lote fijo de 1, p. ej. Core ML)
            _YOLO_BATCH = False
    if res is None:
        res = [det(c, conf=s.det_conf, verbose=False, **det_kw)[0] for c in crops]
    for (x0, y0), r in zip(org, res):
        dd = sv.Detections.from_ultralytics(r)
        if len(dd):
            dd.xyxy = dd.xyxy + np.array([x0, y0, x0, y0], dtype=dd.xyxy.dtype)
            parts.append(dd)
    # el modelo falla con jugadores grandes en la entrada: en una tesela casi a resolución nativa, un jugador cerca de
    # la cámara (140 px) no sale ni con confianza 0,05 y en el fotograma entero (reducido a la mitad) sale con 0,88.
    # Mosaico para los lejanos + fotograma entero para los cercanos: trípode bajo 22 → 27 personas por fotograma y
    # balón visto en 34 → 49 de 60; Las Palmas C 24 → 32 (+100 ms por fotograma)
    d = sv.Detections.merge(parts).with_nms(threshold=0.5, class_agnostic=False) if parts else sv.Detections.empty()
    if getattr(s, "multiscale", True) in (True, "on"):
        full = sv.Detections.from_ultralytics(det(frame, conf=s.det_conf, verbose=False, **det_kw)[0])
        # el fotograma entero solo añade lo que el mosaico no tiene: una caja de otra escala para el mismo jugador
        # (más ancha o más corta) no siempre pasa del 0,5 de IoU y saldría dos veces
        if len(full):
            keep = np.ones(len(full), bool)
            for is_ball in (True, False):                  # el balón a los pies cae dentro de la caja del jugador
                fi = (full.class_id == BALL) == is_ball
                di = (d.class_id == BALL) == is_ball if len(d) else np.zeros(0, bool)
                if fi.any() and di.any():
                    keep[fi] = ios(full.xyxy[fi], d.xyxy[di]).max(axis=1) < 0.5
            if keep.any():
                d = sv.Detections.merge([d, full[keep]]) if len(d) else full[keep]
    return d


RFDETR_WEIGHTS = MODELS / "rfdetr_st2.pth"   # tools/entrenar_rfdetr.py (SoccerTrack v2, una clase «persona»)
RFDETR_TILE = 704
_RFDETR = None
RFDETR_MIN_OVERLAP = 96   # px de solape mínimo entre teselas (un jugador lejano mide ~30-60 px de ancho)
RFDETR_HALF = True        # media precisión en el predictor optimizado (comprobado: tests/eval_rfdetr_st2.py)
_RF_PRED: dict = {}
# Modo rápido (opcional): RF-DETR solo en la fila de teselas de arriba, donde están los jugadores lejanos que YOLO
# pierde; abajo los jugadores son grandes y YOLO (mosaico + fotograma entero) ya los ve. Mitad de teselas en 1080p.
# 7ec8, c438 y 14f4, 27 fotogramas: solo ~1 % de las personas (8/565) aparecían únicamente en la fila de abajo.
RFDETR_TOP_ONLY = os.environ.get("PIZARRA_RF_FAST", "0") == "1"
TEAM_GUARD = os.environ.get("PIZARRA_TEAM_GUARD") == "1"   # ver cal_ok: en prueba (2026-12-06), apagado por defecto
TEAM_GUARD_MIN_ON = 0.6


def even_offsets(length: int, tile: int, min_overlap: int = RFDETR_MIN_OVERLAP) -> list[int]:
    """Teselas repartidas por igual con el solape mínimo: 1920x1080 con 704 px -> 3x2 = 6 teselas (antes 4x2 = 8)."""
    if length <= tile:
        return [0]
    n = int(np.ceil((length - min_overlap) / (tile - min_overlap)))
    return [int(round(v)) for v in np.linspace(0, length - tile, n)]


def _rf_predictor(n: int):
    """Predictor optimizado de rfdetr (lote fijo de n teselas; grafo CUDA en NVIDIA). None si no se puede."""
    if n not in _RF_PRED:
        try:
            import torch
            m = _rfdetr()
            dt = torch.float16 if RFDETR_HALF else torch.float32
            _RF_PRED[n] = m.inference(compile=True, batch_size=n, dtype=dt)
        except Exception as e:  # noqa: BLE001
            print(f"rfdetr optimizado no disponible ({str(e)[:120]}); se usa predict normal", flush=True)
            _RF_PRED[n] = None
    return _RF_PRED[n]


def _rfdetr():
    global _RFDETR
    if _RFDETR is None:
        from rfdetr import RFDETRMedium
        _RFDETR = RFDETRMedium(pretrain_weights=str(RFDETR_WEIGHTS), resolution=RFDETR_TILE)
    return _RFDETR


# El mismo RF-DETR convertido a Core ML: en el chip neuronal tarda la mitad que PyTorch en la GPU (que queda para YOLO).
RFDETR_COREML = MODELS / "rfdetr_st2_704.mlpackage"
_RF_ML = None


def _rf_coreml():
    """Modelo Core ML de RF-DETR, o None (no es un Mac, no está instalado o no carga)."""
    global _RF_ML
    if _RF_ML is None:
        _RF_ML = False
        if sys.platform == "darwin" and RFDETR_COREML.exists() and os.environ.get("PIZARRA_RF_COREML", "1") == "1":
            try:
                import coremltools as ct
                m = ct.models.MLModel(str(RFDETR_COREML), compute_units=ct.ComputeUnit.CPU_AND_NE)
                # primera pasada: si el chip no puede con él, mejor saberlo ahora
                m.predict({"x": np.zeros((1, 3, RFDETR_TILE, RFDETR_TILE), np.float16)})
                _RF_ML = m
            except Exception as e:  # noqa: BLE001
                print(f"RF-DETR en Core ML no disponible ({str(e)[:120]}); se usa PyTorch", flush=True)
    return _RF_ML or None


def _rf_tesela(m, im: np.ndarray, conf: float) -> np.ndarray:
    """Personas de una tesela BGR con Core ML: (n, 5) en píxeles de la tesela."""
    h, w = im.shape[:2]; t = RFDETR_TILE
    if (h, w) != (t, t):                                   # vídeo más bajo que la tesela: se estira, como hace rfdetr
        im = cv2.resize(im, (t, t), interpolation=cv2.INTER_LINEAR)
    x = cv2.dnn.blobFromImage(im, 1 / 255.0, swapRB=True)
    x -= np.array([.485, .456, .406], np.float32)[None, :, None, None]; x /= np.array([.229, .224, .225], np.float32)[None, :, None, None]
    o = list(m.predict({"x": x.astype(np.float16)}).values())
    b, l = (next(v[0] for v in o if v.shape[-1] == k).astype(np.float32) for k in (4, 2))
    p = 1 / (1 + np.exp(-l[:, 0])); k = p >= conf; b, p = b[k], p[k]
    return np.c_[(b[:, 0] - b[:, 2] / 2) * w, (b[:, 1] - b[:, 3] / 2) * h, (b[:, 0] + b[:, 2] / 2) * w, (b[:, 1] + b[:, 3] / 2) * h, p]


def detect_rfdetr(frame: np.ndarray, conf: float) -> np.ndarray:
    """Personas con RF-DETR en mosaico de 704 px (20 % de solape) + NMS. Devuelve (n, 5): x1, y1, x2, y2, confianza.
    SoccerTrack v2 (clips de prueba, 1 de cada 100 fotogramas): recall 99,2 % frente a 94-96 % del detector YOLO."""
    h, w = frame.shape[:2]; t = RFDETR_TILE
    rows_y = even_offsets(h, min(t, h))
    if RFDETR_TOP_ONLY and len(rows_y) > 1:
        rows_y = rows_y[:1]
    org = [(x0, y0) for y0 in rows_y for x0 in even_offsets(w, min(t, w))]
    ml = _rf_coreml()
    if ml is not None:                                     # dos a la vez: mientras una está en el chip, se prepara la otra
        rows = [r + [x0, y0, x0, y0, 0] for (x0, y0), r in zip(org, _pool_rf().map(lambda o: _rf_tesela(ml, frame[o[1]:o[1] + t, o[0]:o[0] + t], conf), org)) if len(r)]
    else:
        from PIL import Image
        tiles = [Image.fromarray(cv2.cvtColor(frame[y0:y0 + t, x0:x0 + t], cv2.COLOR_BGR2RGB)) for x0, y0 in org]
        pred = _rf_predictor(len(tiles)) if min(h, w) >= t else None
        outs = (pred or _rfdetr()).predict(tiles, threshold=conf)
        outs = outs if isinstance(outs, list) else [outs]
        rows = [np.c_[o.xyxy + [x0, y0, x0, y0], o.confidence] for o, (x0, y0) in zip(outs, org) if len(o)]
    if not rows:
        return np.zeros((0, 5), np.float32)
    r = np.concatenate(rows).astype(np.float32)
    r[:, [0, 2]] = r[:, [0, 2]].clip(0, w); r[:, [1, 3]] = r[:, [1, 3]].clip(0, h)    # el modelo se sale un poco por los bordes
    r = r[(r[:, 2] - r[:, 0] >= 2) & (r[:, 3] - r[:, 1] >= 2)]
    if not len(r):
        return np.zeros((0, 5), np.float32)
    r = r[sv.box_non_max_suppression(r, iou_threshold=0.5)]
    # en los bordes de tesela sale medio jugador además del entero: fuera las cajas casi contenidas en otra más segura
    r = r[np.argsort(-r[:, 4])]; keep = np.ones(len(r), bool)
    if len(r) > 1:
        m = ios(r[:, :4], r[:, :4])
        for i in range(1, len(r)):
            if (m[i, :i][keep[:i]] > 0.7).any():
                keep[i] = False
    return r[keep]


def fuse_persons(d: "sv.Detections", rf: np.ndarray) -> "sv.Detections":
    """Sustituye las personas del detector YOLO por las de RF-DETR. Se conserva el balón de YOLO y, para cada caja de
    RF-DETR, el papel (portero/árbitro/jugador) de la caja YOLO que más se le solapa (IoU ≥ 0,3); si no hay, jugador."""
    ball = d[d.class_id == BALL] if len(d) else sv.Detections.empty()
    ball = sv.Detections(xyxy=ball.xyxy, confidence=ball.confidence, class_id=ball.class_id)   # sin data: se fusiona
    if not len(rf):
        return ball
    cls = np.full(len(rf), PLAYER, int)
    pers = d[d.class_id != BALL] if len(d) else sv.Detections.empty()
    ok = np.zeros(len(rf), bool)
    if len(pers):
        m = sv.box_iou_batch(rf[:, :4], pers.xyxy); j = m.argmax(1); ok = m.max(1) >= 0.3
        cls[ok] = pers.class_id[j[ok]]
    # RF-DETR (una sola clase «persona») marca coches aparcados: cajas más anchas que altas. Un jugador así (en el
    # suelo) es raro (0,05 % de las cajas de SoccerTrack) y se conserva si el detector de fútbol también lo ve.
    w, h = rf[:, 2] - rf[:, 0], rf[:, 3] - rf[:, 1]
    keep = ok | (w <= 1.2 * h)
    rf, cls = rf[keep], cls[keep]
    if not len(rf):
        return ball
    p = sv.Detections(xyxy=rf[:, :4], confidence=rf[:, 4], class_id=cls)
    return sv.Detections.merge([ball, p]) if len(ball) else p


REID_WEIGHTS = MODELS / "reid_st2.pt"   # tools/entrenar_reid.py (SoccerTrack v2)
# Ajuste elegido en SoccerTrack v2 (tests/barrido_bytea.py, clips de prueba 118578 y 132877, seguidor crudo):
# pistas por jugador 9,27 → 7,14 y 5,95 → 5,27, pureza 0,877 → 0,904 y 0,943 → 0,978
REID_PARAMS = dict(lam=1.0, min_sim=0.4, sim_rescate=0.85, expand=0.0)


def resolve_detectors(s: "Settings") -> "Settings":
    """Concreta persons/reid 'auto' según lo instalado."""
    from dataclasses import replace
    persons, reid = s.persons, s.reid
    if persons == "auto":
        persons = "yolo"
        if _rf_coreml() is not None:                       # en un Mac basta el modelo convertido, sin instalar rfdetr
            persons = "rfdetr"
        elif RFDETR_WEIGHTS.exists():
            try:
                import rfdetr  # noqa: F401
                persons = "rfdetr"
            except ImportError:
                pass
    if reid == "auto":
        reid = "on" if REID_WEIGHTS.exists() else "off"
    return replace(s, persons=persons, reid=reid)


def new_tracker(track_fps: int, reid: bool = False):
    """ByteTrack (o ByteTrack con huella de apariencia si reid): ver analytics/seguidor.py."""
    if reid:
        from .seguidor import SeguidorApariencia
        return SeguidorApariencia(frame_rate=track_fps, minimum_consecutive_frames=3, minimum_matching_threshold=0.9,
                                  **REID_PARAMS)
    return _bytetrack(track_fps)


def _bytetrack(track_fps: int) -> "sv.ByteTrack":
    """ByteTrack para personas. Emparejar con IoU ≥ 0,1 (por defecto 0,2) y dejar pasar las detecciones de confianza
    baja (0,1-0,3, solo continúan tracks ya existentes: la segunda asociación de BYTE). Con la compensación de cámara,
    en 60 s de Las Palmas C y del trípode bajo: 22 % menos tracks, más detecciones seguidas (53 → 60 % y 77 → 81 %) y
    casi el doble de tracks de más de 10 s en Las Palmas C."""
    return sv.ByteTrack(frame_rate=track_fps, minimum_consecutive_frames=3, minimum_matching_threshold=0.9)


def decide_multiscale(video: Path, det, s, det_kw, n: int = 24) -> dict:
    """¿Compensa pasar también el fotograma entero? Solo si en una muestra del vídeo añade jugadores (cerca de la
    cámara, que el mosaico no ve) o el balón. Cuesta ~40 % más de detección; con cámara alta y lejana no aporta nada
    (Reeplayer +0,3 personas por fotograma) y con trípode bajo sí (+2,2 y balón en 30 de 40 fotogramas en vez de 22)."""
    from dataclasses import replace
    cap = cv2.VideoCapture(str(video))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if not use_tiles(w, h, s):
        cap.release()
        return dict(on=False, reason="sin mosaico")
    s_off, s_on = replace(s, multiscale="off"), replace(s, multiscale="on")
    added = balls_off = balls_on = seen = 0
    for f in np.linspace(0.05 * total, 0.95 * total, n).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(f)); ok, img = cap.read()
        if not ok:
            continue
        a, b = detect(det, img, s_off, det_kw), detect(det, img, s_on, det_kw)
        pa = int(((a.class_id != BALL) & (a.confidence >= s.person_conf)).sum())
        pb = int(((b.class_id != BALL) & (b.confidence >= s.person_conf)).sum())
        added += pb - pa; balls_off += bool((a.class_id == BALL).any()); balls_on += bool((b.class_id == BALL).any())
        seen += 1
    cap.release()
    if not seen:
        return dict(on=False, reason="sin muestras")
    per = added / seen
    ball_gain = (balls_on - balls_off) / seen
    return dict(on=bool(per >= 0.75 or ball_gain >= 0.1), added_per_frame=round(per, 2), ball_gain=round(ball_gain, 2),
                samples=seen)


def ios(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Intersección sobre el área de la caja menor, para cada par (a_i, b_j)."""
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda z: np.clip(z[:, 2] - z[:, 0], 0, None) * np.clip(z[:, 3] - z[:, 1], 0, None)  # noqa: E731
    small = np.minimum(area(a)[:, None], area(b)[None, :])
    return np.where(small > 0, inter / np.maximum(small, 1e-9), 0.0)


def fit_team_classifier(video: Path, det: YOLO, s: Settings, det_kw: dict | None = None) -> TeamClassifier | None:
    crops = []
    det_kw = det_kw or dict(imgsz=s.imgsz, half=s.half)
    cap = cv2.VideoCapture(str(video))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if s.max_frames:
        n = min(n, s.max_frames)
    # repartidos por todo el partido, sin pasar de fit_max_frames (en 90 min, cada 30 fotogramas serían 4.500)
    stride = max(s.fit_stride, n // max(1, s.fit_max_frames))
    gen = sv.get_video_frames_generator(str(video), stride=stride, end=n)
    for frame in tqdm(gen, desc="muestras para equipos"):
        # Usar el mismo mosaico que el análisis: al reducir el fotograma entero
        # los jugadores lejanos pueden desaparecer por completo.
        d = detect(det, frame, s, det_kw)
        selected = (d.class_id == PLAYER) & (d.confidence >= s.person_conf)
        crops.extend(crop for crop in crops_of(frame, d.xyxy[selected]) if crop.size)
    # UMAP con tres componentes y KMeans de dos grupos necesitan varias muestras.
    # Sin evidencia suficiente, no asignar equipos arbitrarios.
    if len(crops) < 5:
        return None
    clf = TeamClassifier(device=s.device)
    clf.fit(crops)
    return clf


def dominant_color(torso: np.ndarray) -> np.ndarray | None:
    """Color dominante del torso (sin césped): k-means de 3 grupos. La mediana mezclaba la camiseta con números,
    piel y sombras (una camiseta azul salía gris).
    El césped se quita por parecido con el FONDO del propio recorte (columnas de los bordes, casi siempre hierba), no
    con un rango fijo de verdes: un rango fijo se llevaba también las camisetas amarillas claras o lima, y lo que
    quedaba de hierba teñía de marrón las rojas."""
    if torso.size == 0 or torso.shape[1] < 4:
        return None
    lab_img = cv2.cvtColor(torso, cv2.COLOR_BGR2LAB).astype(np.float32)
    edge = np.concatenate([lab_img[:, :2].reshape(-1, 3), lab_img[:, -2:].reshape(-1, 3)])
    ref = np.median(edge, axis=0)
    labp = lab_img.reshape(-1, 3)
    hsv = cv2.cvtColor(torso, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    px = torso.reshape(-1, 3).astype(np.float32)
    d_ref = np.sqrt(((labp[:, 1:] - ref[1:]) ** 2).sum(1) + (0.5 * (labp[:, 0] - ref[0])) ** 2)
    edge_is_grass = ref[1] < 122 and ref[2] > 125                       # el fondo del recorte es hierba (a* < 0, b* > 0)
    greenish = (hsv[:, 0] >= 35) & (hsv[:, 0] <= 85) & (hsv[:, 1] > 60) & (hsv[:, 2] < 200)   # verde de verdad
    keep = (d_ref > 16) if edge_is_grass else ~greenish          # con fondo de hierba, una camiseta verde se conserva
    px, hsv = px[keep], hsv[keep]
    if len(px) < 20:
        return None
    cv2.setRNGSeed(0)                                    # mismo recorte, mismo resultado
    _, lab, cen = cv2.kmeans(px, 3, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 15, 1.0), 2,
                             cv2.KMEANS_PP_CENTERS)
    share = np.bincount(lab.ravel(), minlength=3) / len(lab)
    hsv_c = cv2.cvtColor(np.clip(cen, 0, 255).astype(np.uint8)[None], cv2.COLOR_BGR2HSV)[0].astype(float)
    lab_c = cv2.cvtColor(np.clip(cen, 0, 255).astype(np.uint8)[None], cv2.COLOR_BGR2LAB)[0].astype(float)
    # grupos que siguen pareciéndose a la hierba (sombra, rayas del corte): fuera, salvo que no quede otra cosa
    d_grass = np.sqrt(((lab_c[:, 1:] - ref[1:]) ** 2).sum(1) + (0.5 * (lab_c[:, 0] - ref[0])) ** 2)
    grassy = d_grass < 25
    if not edge_is_grass:
        grassy[:] = False
    else:
        # verde (otra franja del césped, más clara u oscura): solo vale si es claramente la camiseta (el grupo mayor y
        # muy distinto de la hierba del fondo), como en una equipación verde
        green = (hsv_c[:, 0] >= 35) & (hsv_c[:, 0] <= 85) & (hsv_c[:, 1] > 50)
        grassy |= green & ~((share >= 0.45) & (d_grass > 30))
    ok = [i for i in range(3) if share[i] >= 0.22 and not grassy[i]] or [i for i in range(3) if share[i] >= 0.22]
    if not ok:
        return None
    top = max(ok, key=lambda i: share[i])
    # camiseta blanca o clara (crema, amarillo pálido, celeste) u oscura (negra, azul marino): el grupo mayor
    if share[top] >= 0.38 and ((hsv_c[top, 2] > 150 and hsv_c[top, 1] < 110) or hsv_c[top, 2] < 70):
        return cen[top]
    # camiseta de color: el grupo más saturado con peso suficiente (el mayor puede ser el dorsal o una sombra)
    return cen[max(ok, key=lambda i: hsv_c[i, 1])]


KIT_COLORS_V = 12      # versión del cálculo de color de equipación (al cambiarlo, los análisis reutilizados lo rehacen)


def kit_colors_from_video(video: Path, dets: pd.DataFrame, team_of_track: dict, per_team: int = 40) -> dict:
    """Color de cada equipo con recortes del vídeo ya analizado (para recalcular sin volver a detectar)."""
    d = dets[dets["cls"] == PLAYER].copy()
    d["team"] = d["track_id"].map(team_of_track)
    d = d[d["team"].isin(["A", "B"])]
    d["h"] = d["y2"] - d["y1"]
    cap = cv2.VideoCapture(str(video))
    groups = {}
    for k in ("A", "B"):
        s = d[(d["team"] == k) & (d["h"] >= d["h"].quantile(0.6))]
        if not len(s):
            continue
        s = s.sample(min(per_team, len(s)), random_state=0).sort_values("frame")
        doms = []
        for r in s.itertuples():
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(r.frame))
            ok, img = cap.read()
            if not ok:
                continue
            c = img[max(0, int(r.y1)):int(r.y2), max(0, int(r.x1)):int(r.x2)]
            h = c.shape[0]
            dom = dominant_color(c[int(h * 0.15):int(h * 0.5)]) if h > 8 else None
            if dom is not None:
                doms.append(dom)
        if doms:
            groups[k] = kit_groups(np.stack(doms))
    out = {k: kit_hex(g[0][1]) for k, g in groups.items()}
    hx = lambda h: np.array([int(h[5:7], 16), int(h[3:5], 16), int(h[1:3], 16)], float)    # "#rrggbb" → BGR
    # si los dos salen iguales (el clasificador mezcló equipaciones en uno), el que tiene un segundo color con peso
    # suficiente y distinto del otro equipo se queda con ese
    if len(groups) == 2 and (_lab_dist(groups["A"][0][1], groups["B"][0][1]) < 18
                             or _lab_dist(hx(out["A"]), hx(out["B"])) < 18):
        for k, o in (("B", "A"), ("A", "B")):
            alt = [c for share, c in groups[k][1:] if share >= 0.25 and _lab_dist(c, groups[o][0][1]) >= 25]
            if alt:
                out[k] = kit_hex(alt[0])
                break
        else:
            return {}                                     # dos equipos del mismo color: mejor los colores por defecto
    return out


def _lab_dist(a, b) -> float:
    la = cv2.cvtColor(np.uint8([[np.clip(a, 0, 255)]]), cv2.COLOR_BGR2LAB)[0, 0].astype(float)
    lb = cv2.cvtColor(np.uint8([[np.clip(b, 0, 255)]]), cv2.COLOR_BGR2LAB)[0, 0].astype(float)
    return float(np.linalg.norm(la - lb))


def kit_groups(doms: np.ndarray) -> list:
    """Colores de camiseta de un equipo agrupados (k-means de 2 en Lab): [(peso, color BGR mediano)], el mayor primero."""
    # muestras verdes (hierba que se coló en el recorte): fuera, salvo que sean la mayoría (equipación verde)
    hsv = cv2.cvtColor(np.clip(doms, 0, 255).astype(np.uint8)[None], cv2.COLOR_BGR2HSV)[0].astype(float)
    green = (hsv[:, 0] >= 28) & (hsv[:, 0] <= 90) & (hsv[:, 1] > 50)
    if green.mean() < 0.5 and (~green).sum() >= 3:
        doms = doms[~green]
    if len(doms) < 6:
        return [(1.0, np.median(doms, axis=0))]
    lab = cv2.cvtColor(np.clip(doms, 0, 255).astype(np.uint8)[None], cv2.COLOR_BGR2LAB)[0].astype(np.float32)
    lab[:, 0] *= 0.4                                     # agrupar por color más que por luz (sombra y sol del mismo color)
    cv2.setRNGSeed(0)
    _, lb, _ = cv2.kmeans(lab, 2, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0), 3,
                          cv2.KMEANS_PP_CENTERS)
    lb = lb.ravel()

    def rep(c: np.ndarray) -> np.ndarray:
        """Color representativo del grupo: con color, la mediana de la mitad más saturada (la camiseta con buena luz;
        en sombra el azul marino se vuelve gris pizarra); blanco o negro, la mediana de todo."""
        sat = cv2.cvtColor(np.clip(c, 0, 255).astype(np.uint8)[None], cv2.COLOR_BGR2HSV)[0][:, 1].astype(float)
        if np.median(sat) > 25 and len(c) >= 4:
            c = c[sat >= np.median(sat)]
        return np.median(c, axis=0)
    gs = [(float((lb == i).mean()), rep(doms[lb == i])) for i in (0, 1) if (lb == i).any()]
    return sorted(gs, key=lambda g: -g[0])


def kit_hex(bgr: np.ndarray) -> str:
    """Color de equipación legible en la interfaz: se conserva el tono, pero se evita casi negro (invisible
    sobre fondo oscuro) y se aviva un poco la saturación, que la compresión de vídeo apaga."""
    hsv = cv2.cvtColor(np.uint8([[np.clip(bgr, 0, 255)]]), cv2.COLOR_BGR2HSV)[0, 0].astype(float)
    whiteish = hsv[2] > 170 and hsv[1] < 70        # blanca o crema (la compresión tiñe el blanco)
    # negra o muy oscura con el tinte verdoso de la hierba o de la luz (un azul marino conserva su tono)
    darkish = hsv[2] < 85 and (hsv[1] < 60 or 15 <= hsv[0] <= 90)
    if whiteish:
        hsv[1] = min(hsv[1], 12)
    elif darkish:
        hsv[1] = min(hsv[1], 30)
    elif hsv[1] > 35 and hsv[2] > 150 and hsv[1] < 150:
        # color claro y suave (celeste, amarillo pálido): avivar poco; con el aumento normal un celeste acaba en azul
        # rey y se confunde con otro club
        hsv[1] = float(np.clip(hsv[1] * 1.2, 90, 140))
    elif hsv[1] > 35:                     # la camiseta tiene color: que se reconozca el tono
        hsv[1] = float(np.clip(hsv[1] * 1.8, 130, 255))
    hsv[2] = float(np.clip(hsv[2] * 1.1, 70, 250))
    if not whiteish and not darkish and hsv[1] > 35 and (hsv[0] <= 25 or hsv[0] >= 165):
        # rojo, naranja o amarillo en sombra parecen marrones: más luz, pero conservando la diferencia de claridad
        # entre equipos (un naranja claro y un rojo oscuro no deben acabar iguales)
        hsv[2] = max(hsv[2], min(200.0, hsv[2] * 1.5))
    b, g, r = cv2.cvtColor(np.uint8([[hsv]]), cv2.COLOR_HSV2BGR)[0, 0]
    return f"#{r:02x}{g:02x}{b:02x}"


def _frames_ahead(video: Path, total: int, stride: int, ahead: int = 8, desde: int = 0):
    """Fotogramas 0, stride, 2·stride… leídos en otro hilo (cola de `ahead`): la lectura no espera al análisis y los
    fotogramas saltados solo se avanzan (grab), sin convertir la imagen. `desde`: al seguir un análisis cortado, se llega
    avanzando (saltar en el vídeo no siempre cae en el fotograma exacto)."""
    import queue, threading
    q: queue.Queue = queue.Queue(maxsize=ahead); END = object()

    def run():
        cap = cv2.VideoCapture(str(video))
        try:
            for f in range(total):
                if f % stride or f < desde:
                    if not cap.grab():
                        break
                    continue
                ok, img = cap.read()
                if not ok:
                    break
                q.put((f, img))
        finally:
            cap.release(); q.put(END)
    threading.Thread(target=run, daemon=True).start()
    while (item := q.get()) is not END:
        yield item


def _comprobar_encuadre(video: Path, det, s: Settings, det_kw, info) -> None:
    """Medio minuto para saber si se ve a bastantes jugadores, antes de gastar una hora."""
    import subprocess
    from dataclasses import replace
    from .encuadre import EncuadreCercano, insuficiente, previo
    solo_yolo = replace(s, persons="yolo")                   # para contar basta, y es el doble de rápido

    def leer(f):                                             # salta al fotograma clave más cercano: no hay que descodificar hasta ahí
        b = subprocess.run(["ffmpeg", "-v", "error", "-noaccurate_seek", "-ss", f"{f / info.fps:.3f}", "-i", str(video), "-frames:v", "1",
                            "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True).stdout
        return np.frombuffer(b, np.uint8).reshape(info.height, info.width, 3).copy() if len(b) == info.width * info.height * 3 else None

    def contar(im):
        d = detect(det, im, solo_yolo, det_kw)
        return int(((d.class_id != BALL) & (d.confidence >= 0.3)).sum())   # la misma confianza con que se midió el umbral
    n, jug = previo(leer, contar, info.total_frames), s.pitch.players
    print(f"encuadre: {n} personas a la vista, de {2 * jug} jugadores", flush=True)
    if insuficiente(n, jug):
        raise EncuadreCercano(round(n))


def _avance(carpeta: Path, video: Path, s: Settings):
    from dataclasses import replace
    from .avance import Avance, firma
    aqui = Path(__file__).resolve().parent
    # todo el código que pasa por el bucle; con otro código o modelo, lo guardado no encaja con lo que falta
    s = replace(s, comprobar_encuadre=False)
    return Avance(carpeta, firma(video, repr((s, TEAM_GUARD)), sorted(aqui.glob("*.py")) + sorted((aqui.parent / "models").glob("*"))))


def extract(video: Path, s: Settings, avance: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Devuelve (detecciones de personas, balón por frame, metadatos). `avance`: carpeta donde se guarda por dónde va,
    para seguir si se corta (analytics/avance.py)."""
    info = sv.VideoInfo.from_video_path(str(video))
    det, pitch, det_kw, pitch_kw, backend = load_models(s)
    t_fit = time.time()
    s = resolve_detectors(s)                              # rfdetr / huella si están instalados
    guardado = _avance(avance, video, s) if avance is not None else None
    previo = guardado.leer() if guardado is not None else None
    e0, listas0 = previo if previo else ({}, {})
    if s.comprobar_encuadre and not previo:
        _comprobar_encuadre(video, det, s, det_kw, info)
    if previo:                                            # los mismos grupos: volver a aprenderlos podría cambiar A por B
        team_clf = None
        if e0["equipos"] is not None:
            team_clf = TeamClassifier(device=s.device)
            team_clf.reducer, team_clf.cluster_model = e0["equipos"]
    else:
        team_clf = fit_team_classifier(video, det, s, det_kw)
    fit_seconds = time.time() - t_fit

    ms_info = None
    if s.multiscale == "auto":                            # ¿fotograma entero además del mosaico? (muestra de 24)
        from dataclasses import replace as _replace
        ms_info = e0["ms_info"] if previo else decide_multiscale(video, det, s, det_kw)
        s = _replace(s, multiscale="on" if ms_info["on"] else "off")
        print(f"varias escalas: {'sí' if ms_info['on'] else 'no'} {ms_info}", flush=True)
    track_fps = max(1, round(info.fps / s.frame_stride))
    huella = None
    if s.reid == "on":
        from .reid_red import Huella
        huella = Huella(REID_WEIGHTS, device=s.device)
    print(f"personas: {s.persons} · seguimiento con huella: {s.reid}", flush=True)
    tracker = new_tracker(track_fps, huella is not None)
    # movimiento de cámara medido con el fondo: compensa el seguimiento y se guarda (camera_flow.npz) para estabilizar
    # la calibración sin volver a leer el vídeo
    from .cmc import CameraMotion, compensate
    cam_motion = CameraMotion(video, info.width, info.height) if s.cmc else None
    flow_rows: list = []
    hom = PitchHomography(s.kp_conf, pitch=s.pitch)
    id_offset, max_id = 0, 0
    team_votes: dict[int, list[int]] = defaultdict(list)
    other_cols: dict[int, list] = defaultdict(list)       # ídem, detecciones de árbitro/portero
    track_cols: dict[int, list] = defaultdict(list)       # color del torso por track (teamcolor.refine, issue #3)
    cal_n: dict[int, int] = defaultdict(int)              # fotogramas con calibración de cada track …
    off_n: dict[int, int] = defaultdict(int)              # … y cuántos de ellos con los pies fuera del campo
    track_v: dict[int, list] = defaultdict(list)
    track_kit: dict[int, list] = defaultdict(list)        # color dominante (BGR) para mostrar la equipación
    from .teamcolor import torso_lab as _torso_lab
    prev_hist = None
    segment = 0

    rows, ball_rows, cand_rows, hom_rows, cuts, hom_ok = [], [], [], [], [], 0
    kit_v: dict[int, list[float]] = defaultdict(list)  # brillo de la camiseta por cluster
    kit_bgr: dict[int, list[np.ndarray]] = defaultdict(list)  # color medio de la camiseta por cluster
    total = info.total_frames if s.max_frames is None else min(info.total_frames, s.max_frames)
    t0 = time.time()
    uniones = sorted(s.cortes)
    directo = None
    if s.live:
        from .directo import Directo
        directo = Directo(s.live, info.fps, total, s.person_conf)

    def estado(siguiente: int) -> dict:
        """Todo lo que pasa de un fotograma al siguiente. Lo que se añada al bucle tiene que estar aquí (y abajo)."""
        return dict(siguiente=siguiente, lleva=time.time() - t0, fit_seconds=fit_seconds, ms_info=ms_info,
                    equipos=None if team_clf is None else (team_clf.reducer, team_clf.cluster_model),
                    tracker=tracker, hom={k: getattr(hom, k) for k in ("H", "age", "n_points", "raw")},
                    camara=None if cam_motion is None else (cam_motion.prev, cam_motion.prev_boxes),
                    id_offset=id_offset, max_id=max_id, segment=segment, prev_hist=prev_hist, hom_ok=hom_ok,
                    uniones=uniones, team_votes=team_votes, other_cols=other_cols, track_cols=track_cols, cal_n=cal_n,
                    off_n=off_n, track_v=track_v, track_kit=track_kit)
    listas = dict(rows=rows, ball_rows=ball_rows, cand_rows=cand_rows, hom_rows=hom_rows, cuts=cuts, flow_rows=flow_rows)
    desde = 0
    if previo:
        desde, fit_seconds, tracker = e0["siguiente"], e0["fit_seconds"], e0["tracker"]
        t0 = time.time() - e0["lleva"]
        for k, v in e0["hom"].items():
            setattr(hom, k, v)
        if cam_motion is not None:
            cam_motion.prev, cam_motion.prev_boxes = e0["camara"]
        id_offset, max_id, segment, prev_hist, hom_ok, uniones = (
            e0[k] for k in ("id_offset", "max_id", "segment", "prev_hist", "hom_ok", "uniones"))
        team_votes, other_cols, track_cols, cal_n, off_n, track_v, track_kit = (
            e0[k] for k in ("team_votes", "other_cols", "track_cols", "cal_n", "off_n", "track_v", "track_kit"))
        for k, v in listas0.items():
            listas[k].extend(v)
        print(f"reanudado en el fotograma {desde} de {total}", flush=True)
    for f, frame in tqdm(_frames_ahead(video, total, s.frame_stride, desde=desde) if desde < total else (),
                         total=(total + s.frame_stride - 1) // s.frame_stride,
                         initial=min(desde, total + s.frame_stride - 1) // s.frame_stride, desc="procesando"):
        if guardado is not None and guardado.toca():       # antes de tocar nada de este fotograma
            guardado.guardar(estado(f), listas)

        # Corte de cámara
        hist = frame_hist(frame)
        union = bool(uniones) and f >= uniones[0]
        if union:
            uniones.pop(0)
        if prev_hist is not None and (union or cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL) < s.cut_threshold):
            cuts.append(f)
            segment += 1
            id_offset = max_id
            tracker = new_tracker(track_fps, huella is not None)
            hom.reset()
        prev_hist = hist

        # Campo (cada pitch_every fotogramas; en los demás se mantiene la última homografía suavizada)
        # el modelo del campo también en otro hilo: se solapa con la detección y se recoge al final
        pitch_job = (_pool().submit(lambda fr: sv.KeyPoints.from_ultralytics(pitch(fr, verbose=False, **pitch_kw)[0]), frame)
                     if (f // s.frame_stride) % s.pitch_every == 0 or hom.raw is None else None)
        flow_job = _pool().submit(cam_motion.flow, frame) if cam_motion is not None else None
        d = detect(det, frame, s, det_kw)
        if directo is not None:
            directo(f, frame, d)
        kp = pitch_job.result() if pitch_job is not None else None
        H = None
        if kp is None:
            H = hom.H
        elif len(kp.xy) > 0:
            conf = kp.confidence[0] if kp.confidence is not None else np.ones(len(kp.xy[0]))
            H = hom.update(kp.xy[0], conf, (info.width, info.height))
        else:
            H = hom.update(np.zeros((0, 2)), np.zeros(0), (info.width, info.height))
        hom_ok += H is not None
        if hom.raw is not None:
            hom_rows.append(dict(frame=f, segment=segment, **{f"h{i}": v for i, v in enumerate(hom.raw.flatten())}))

        # (detección, movimiento de cámara y campo lanzados arriba, en paralelo)

        balls = d[d.class_id == BALL]
        if len(balls):                                     # todos: el de más confianza puede ser el de repuesto
            bxy = balls.get_anchors_coordinates(sv.Position.CENTER)
            bm = to_pitch(H, balls.get_anchors_coordinates(sv.Position.BOTTOM_CENTER))
            de_f = [dict(frame=f, x_px=p[0], y_px=p[1], x=q[0], y=q[1], conf=float(c))
                    for p, q, c in zip(bxy, bm, balls.confidence)]
            cand_rows.extend(de_f)
            ball_rows.append(max(de_f, key=lambda r: r["conf"]))

        # personas: las de confianza baja solo sirven para continuar tracks (ByteTrack no abre tracks con ellas)
        people = d[(d.class_id != BALL) & (d.confidence >= TRACK_LOW_CONF)]
        if cam_motion is not None:
            Mc, good_c, ni_c, gray_c = flow_job.result()
            cam_motion.commit(gray_c, people.xyxy[people.confidence >= s.person_conf])
            if cuts and cuts[-1] == f:                     # corte de plano: no hay movimiento que llevar
                Mc, good_c = np.eye(3), False
            flow_rows.append((f, Mc, good_c, ni_c))
            if good_c:
                compensate(tracker, Mc)
        if huella is not None:
            people = tracker.update_with_detections(people, huella(frame, people.xyxy, people.confidence))
        else:
            people = tracker.update_with_detections(people)
        if len(people) == 0:
            continue
        ids = people.tracker_id + id_offset
        max_id = max(max_id, int(ids.max()))

        feet_px = people.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
        feet_m = to_pitch(H, feet_px)

        # Fuera del campo (público, banquillo): solo se MARCA. Descartar aquí con la calibración automática
        # perdía jugadores reales cuando esa calibración era mala; metrics.compute filtra con la definitiva.
        on = np.ones(len(people), bool)
        if H is not None:
            m = s.off_pitch_margin
            on = ((feet_m[:, 0] > -m) & (feet_m[:, 0] < s.pitch.length + m) &
                  (feet_m[:, 1] > -m) & (feet_m[:, 1] < s.pitch.width + m))

        # Protección (PIZARRA_TEAM_GUARD=1): si la mayoría de los detectados caen «fuera», la calibración de ese
        # fotograma está mal (c438, campo amarillo pintado dentro): no se usa para filtrar equipos ni público
        cal_ok = H is not None and not (TEAM_GUARD and len(on) >= 6 and on.mean() < TEAM_GUARD_MIN_ON)
        if cal_ok:
            for i, tid in enumerate(ids):
                cal_n[tid] += 1
                off_n[tid] += int(not on[i])
        on_vote = on if (cal_ok or not TEAM_GUARD) else np.ones(len(people), bool)

        # Votos de equipo solo para tracks que aún no tienen suficientes, y solo con los pies dentro del campo
        # (el público y los suplentes que detecta RF-DETR contaminaban los equipos; el filtro por color del césped
        # falló con calvas de tierra y hierba seca, así que se usa la calibración cuando existe).
        need = [i for i, (tid, c, cf) in enumerate(zip(ids, people.class_id, people.confidence))
                if c == PLAYER and cf >= s.person_conf and on_vote[i] and len(team_votes[tid]) < s.team_votes]
        if need and team_clf is not None:
            crops = crops_of(frame, people.xyxy[need])
            preds = team_clf.predict(crops)
            for i, p, c in zip(need, preds, crops):
                team_votes[ids[i]].append(int(p))
                h = c.shape[0]
                torso = c[int(h * 0.15):int(h * 0.5)]
                if torso.size:
                    track_v[ids[i]].append(float(cv2.cvtColor(torso, cv2.COLOR_BGR2HSV)[..., 2].mean()))
                    # color de la camiseta: mediana de los píxeles del torso que no son césped
                    dom = dominant_color(torso)
                    if dom is not None:
                        track_kit[ids[i]].append(dom)
                    tl = _torso_lab(torso)
                    if tl is not None:
                        track_cols[ids[i]].append(tl)

        # color también de los vistos como árbitro/portero (comprobación de árbitros, analytics/arbitros.py)
        other = [i for i, (tid, c, cf) in enumerate(zip(ids, people.class_id, people.confidence))
                 if c != PLAYER and cf >= s.person_conf and len(other_cols[tid]) < s.team_votes]
        for i, c in zip(other, crops_of(frame, people.xyxy[other]) if other else []):
            tl = _torso_lab(c[int(c.shape[0] * 0.15):int(c.shape[0] * 0.5)]) if c.size else None
            if tl is not None:
                other_cols[ids[i]].append(tl)

        for i in range(len(people)):
            x1, y1, x2, y2 = people.xyxy[i]
            rows.append(dict(
                frame=f, segment=segment, track_id=int(ids[i]), cls=int(people.class_id[i]),
                conf=float(people.confidence[i]), x1=x1, y1=y1, x2=x2, y2=y2,
                foot_x_px=feet_px[i, 0], foot_y_px=feet_px[i, 1],
                x=feet_m[i, 0], y=feet_m[i, 1], on_pitch_auto=bool(on[i])))

    if guardado is not None:                               # lo que viene después también puede cortarse: no repetir la detección
        guardado.guardar(estado(total), listas)
    elapsed = time.time() - t0
    columns = ['frame', 'segment', 'track_id', 'cls', 'conf', 'x1', 'y1', 'x2', 'y2',
               'foot_x_px', 'foot_y_px', 'x', 'y', 'on_pitch_auto']
    dets = pd.DataFrame(rows, columns=columns)
    votes = {tid: Counter(v).most_common(1)[0][0] for tid, v in team_votes.items() if v}
    # comprobación con el color del torso: petos, focos, árbitro sin clase propia (issue #3)
    from .teamcolor import refine as _refine_teams
    # público y suplentes: tracks que, cuando hay calibración, están casi siempre fuera del campo. Sin esto, en los
    # fotogramas sin calibrar se cuelan y el color agrupa «ropa oscura de la grada» como un equipo (7ec8).
    outside = {t for t in track_cols if cal_n[t] >= 5 and off_n[t] / cal_n[t] > 0.5}
    votes = {t: v for t, v in votes.items() if t not in outside}
    votes, team_check = _refine_teams(votes, {t: c for t, c in track_cols.items() if t not in outside})
    team_check["outside_tracks"] = len(outside)
    for tid, t in votes.items():
        kit_v[t].extend(track_v.get(tid, []))
        # color de la camiseta: mediana Lab del torso (teamcolor.torso_lab), mejor que dominant_color, que con camisetas
        # amarillas a la sombra elegía el grupo de sombra y daba gris (7ec8); dominant_color queda de respaldo
        if track_cols.get(tid):
            kit_bgr[t].extend(cv2.cvtColor(np.uint8([[np.clip(l, 0, 255)]]), cv2.COLOR_LAB2BGR)[0, 0].astype(float)
                              for l in track_cols[tid])
        else:
            kit_bgr[t].extend(track_kit.get(tid, []))
    # Equipo 0 ("A") = equipación más clara, para que el nombre no dependa del azar de KMeans
    swapped = bool(kit_v[0] and kit_v[1] and np.mean(kit_v[0]) < np.mean(kit_v[1]))
    if swapped:
        votes = {tid: 1 - t for tid, t in votes.items()}
    kit_colors = {}
    for cl, key in ((0, "B" if swapped else "A"), (1, "A" if swapped else "B")):
        if kit_bgr[cl]:
            kit_colors[key] = kit_hex(np.median(np.stack(kit_bgr[cl]), axis=0))
    dets["team_vote"] = dets["track_id"].map(votes)
    homs = pd.DataFrame(hom_rows)
    ball = pd.DataFrame(ball_rows, columns=["frame", "x_px", "y_px", "x", "y", "conf"])
    # fps exactos: supervision trunca 29,97 a 29 y eso desfasa 18 s cada 10 min
    cap = cv2.VideoCapture(str(video))
    fps_exact = cap.get(cv2.CAP_PROP_FPS) or float(info.fps)
    cap.release()
    meta = dict(video=video.name, fps=round(fps_exact, 5), width=info.width, height=info.height,
                team_classifier="trained" if team_clf is not None else "insufficient_samples",
                frames=total, seconds=round(total / fps_exact, 2), processing_seconds=round(elapsed, 1),
                processing_fps=round(total / elapsed, 2), camera_cuts=cuts,
                # sobre los fotogramas analizados (con frame_stride=2, la mitad del vídeo)
                homography_coverage=round(hom_ok / max(1, -(-total // s.frame_stride)), 3),
                ball_detection_coverage=round(len(ball) / max(1, -(-total // s.frame_stride)), 3),
                pitch_m=[s.pitch.length, s.pitch.width], profile=s.pitch.to_dict(), device=s.device, backend=backend, frame_stride=s.frame_stride,
                team_fit_seconds=round(fit_seconds, 1), pitch_every=s.pitch_every,
                kit_colors=kit_colors, kit_colors_v=KIT_COLORS_V,
                kit_brightness=dict(zip("AB", sorted((round(float(np.mean(v)), 1) for v in kit_v.values() if v), reverse=True))))
    meta["team_check"] = team_check
    from .teamcolor import descriptor as _desc
    _lab = {}
    for tid in set(track_cols) | set(other_cols):
        v = _desc(track_cols.get(tid, []) + other_cols.get(tid, []))
        if v is not None:
            _lab[str(int(tid))] = [round(float(x), 2) for x in v]
    meta["track_lab"] = _lab
    meta["persons"], meta["reid"] = s.persons, s.reid
    meta["multiscale"] = ms_info if ms_info is not None else dict(on=s.multiscale == "on")
    if flow_rows:                                         # lo guarda analyze.py (camera_flow.npz) y lo quita de meta
        meta["cmc"] = True
        meta["_camera_flow"] = dict(frames=np.array([r[0] for r in flow_rows]), M=np.array([r[1] for r in flow_rows]),
                                    ok=np.array([r[2] for r in flow_rows]), inliers=np.array([r[3] for r in flow_rows]),
                                    stride=s.frame_stride)
    # si se reanuda un análisis empezado con otra versión, faltan los candidatos del principio: mejor ninguno que a medias
    if {r["frame"] for r in cand_rows} == {r["frame"] for r in ball_rows}:
        meta["_ball_candidates"] = pd.DataFrame(cand_rows, columns=["frame", "x_px", "y_px", "x", "y", "conf"])
    return dets, ball, homs, meta
