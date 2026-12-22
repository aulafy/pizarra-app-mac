"""Pose 2D por fotograma con RTMPose-m (Body7 → Halpe26: 17 puntos COCO + cabeza, cuello, pelvis, dedos y talones) y detector de personas YOLOX-m, vía onnxruntime.

EXPERIMENTAL.

Pesos (Apache-2.0, OpenMMLab, exportados por ellos a ONNX) en `models/movimiento/` (grupo «movimiento» de analytics/models_manifest.json); ver README para la fuente y
las sumas SHA-256. No se ejecuta código de terceros: solo se cargan grafos ONNX con onnxruntime.

Proveedores: CoreML (Apple Silicon) si está disponible, si no CPU.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

PESOS = Path(__file__).resolve().parents[2] / "models" / "movimiento"
POSE_ONNX = PESOS / "rtmpose-m_simcc-body7_pt-body7-halpe26_700e-256x192-4d3e73dd_20230605.onnx"
DET_ONNX = PESOS / "yolox_m_8xb8-300e_humanart-c2c7a14a.onnx"

# Índices Halpe26 (i = izquierda del jugador, d = derecha)
NOMBRES = ["nariz", "ojo_i", "ojo_d", "oreja_i", "oreja_d", "hombro_i", "hombro_d", "codo_i", "codo_d",
           "muneca_i", "muneca_d", "cadera_i", "cadera_d", "rodilla_i", "rodilla_d", "tobillo_i", "tobillo_d",
           "cabeza", "cuello", "pelvis", "dedo_gordo_i", "dedo_gordo_d", "dedo_peq_i", "dedo_peq_d", "talon_i", "talon_d"]
NK = len(NOMBRES)
ARISTAS = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12),
           (11, 13), (13, 15), (12, 14), (14, 16), (17, 18), (18, 5), (18, 6),
           (15, 24), (15, 20), (20, 22), (24, 20), (16, 25), (16, 21), (21, 23), (25, 21)]


def _sesion(ruta: Path, coreml: bool = True):
    import onnxruntime as ort
    prov = ["CPUExecutionProvider"]
    if coreml and "CoreMLExecutionProvider" in ort.get_available_providers():
        prov = ["CoreMLExecutionProvider", "CPUExecutionProvider"]
    try:
        return ort.InferenceSession(str(ruta), providers=prov)
    except Exception:                                                     # CoreML no acepta algún operador
        return ort.InferenceSession(str(ruta), providers=["CPUExecutionProvider"])


class DetectorPersonas:
    """YOLOX-m (Human-Art). Devuelve cajas [x1, y1, x2, y2, score] en píxeles de la imagen original."""

    def __init__(self, coreml: bool = True):
        self.s = _sesion(DET_ONNX, False)                                 # CoreML falla en el NMS del grafo

    def __call__(self, img: np.ndarray, umbral: float = 0.4) -> np.ndarray:
        h, w = img.shape[:2]
        r = min(640 / h, 640 / w)
        nh, nw = int(round(h * r)), int(round(w * r))
        lienzo = np.full((640, 640, 3), 114, np.uint8)
        lienzo[:nh, :nw] = cv2.resize(img, (nw, nh))
        x = lienzo.transpose(2, 0, 1)[None].astype(np.float32)           # BGR, sin normalizar (pipeline.json)
        dets, labels = self.s.run(None, {"input": x})
        d, lab = dets[0], labels[0]
        d = d[(lab == 0) & (d[:, 4] >= umbral)]
        d[:, :4] /= r
        return d


class EstimadorPose:
    """RTMPose-m SimCC, entrada 256×192. Devuelve (26, 2) puntos y (26,) confianzas para una caja."""

    def __init__(self, coreml: bool = True):
        self.s = _sesion(POSE_ONNX, coreml)
        self.mean = np.array([123.675, 116.28, 103.53], np.float32)
        self.std = np.array([58.395, 57.12, 57.375], np.float32)

    def __call__(self, img: np.ndarray, caja) -> tuple[np.ndarray, np.ndarray]:
        x1, y1, x2, y2 = caja[:4]
        if not np.isfinite([x1, y1, x2, y2]).all() or x2 - x1 < 2 or y2 - y1 < 2:   # caja vacía: sin pose
            return np.full((NK, 2), np.nan, np.float32), np.zeros(NK, np.float32)
        c = np.array([(x1 + x2) / 2, (y1 + y2) / 2], np.float32)
        bw, bh = (x2 - x1) * 1.25, (y2 - y1) * 1.25
        if bw / bh > 192 / 256:                                           # mantener aspecto 3:4
            bh = bw * 256 / 192
        else:
            bw = bh * 192 / 256
        esc = 192 / bw
        M = np.array([[esc, 0, 96 - c[0] * esc], [0, esc, 128 - c[1] * esc]], np.float32)
        recorte = cv2.warpAffine(img, M, (192, 256), flags=cv2.INTER_LINEAR)
        rgb = (recorte[:, :, ::-1].astype(np.float32) - self.mean) / self.std
        sx, sy = self.s.run(None, {"input": rgb.transpose(2, 0, 1)[None]})
        ix, iy = sx[0].argmax(1), sy[0].argmax(1)
        conf = np.minimum(sx[0].max(1), sy[0].max(1))
        pts = np.stack([ix / 2.0, iy / 2.0], 1)                           # SimCC split ratio 2
        pts = (pts - M[:, 2]) / esc
        return pts.astype(np.float32), np.clip(conf, 0, 1).astype(np.float32)


def _iou(a, b) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


def histograma(img: np.ndarray):
    """Firma de un fotograma: histograma HSV normalizado y miniatura en grises 64×36."""
    peq = cv2.resize(img, (160, 90), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(peq, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1], None, [32, 16], [0, 180, 0, 256])
    gris = cv2.resize(cv2.cvtColor(peq, cv2.COLOR_BGR2GRAY), (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32)
    return cv2.normalize(h, h).flatten(), gris


def diferencia(f1, f2) -> float:
    """Cambio entre dos fotogramas: diferencia media en grises + penalización si cambian los colores."""
    return float(np.mean(np.abs(f1[1] - f2[1]))) + 40 * (1 - cv2.compareHist(f1[0], f2[0], cv2.HISTCMP_CORREL))


def es_corte(d_antes: float, d: float, d_despues: float, minimo: float = 20.0) -> bool:
    """Un cambio de plano es un pico AISLADO de diferencia: grande entre dos fotogramas y pequeño antes y después.
    Así no confundimos un primer plano con mucho movimiento (diferencia alta sostenida) ni un paneo rápido (en un
    partido amateur medimos ≤ 13) con un corte."""
    return d > minimo and d > 2 * max(d_antes, d_despues)


def caja_de_puntos(p: np.ndarray, c: np.ndarray, forma) -> np.ndarray:
    """Caja que envuelve los puntos fiables (con margen), como hace el modo de seguimiento de RTMPose."""
    q = p[c > 0.3]
    x1, y1 = q.min(0); x2, y2 = q.max(0)
    w, h = x2 - x1, y2 - y1
    m = 0.1
    return np.array([max(0, x1 - m * w), max(0, y1 - m * h), min(forma[1], x2 + m * w), min(forma[0], y2 + m * h), 1.0])


def poses_de_video(video: Path, inicio: float = 0.0, fin: float | None = None, caja_inicial=None,
                   cajas_por_fotograma: dict[int, list] | None = None, coreml: bool = True, progreso=True, cada_det: int = 5):
    """Se detiene en el primer cambio de plano (corte_s) y, si hay uno en el primer medio segundo, empieza tras él.
    Sigue a UNA persona: la más grande del primer fotograma (o la que solape con `caja_inicial`) y luego la de
    mayor IoU con la anterior (o, si se pierde, la cercana de tamaño parecido durante ~1 s). `cajas_por_fotograma` (índice relativo → caja) evita el detector (tracks de Pizarra).

    Devuelve dict con pts (T,26,2), conf (T,26), cajas (T,4), fps, tamaño y los fotogramas (BGR) del tramo."""
    det = None if cajas_por_fotograma else DetectorPersonas(coreml)
    pose = EstimadorPose(coreml)
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = float(fps) if fps and np.isfinite(fps) and fps > 0 else 25.0
    cap.set(cv2.CAP_PROP_POS_MSEC, inicio * 1000)
    # mismo redondeo que las cajas de analizar.py (round), para que cajas y fotogramas cuadren
    n_max = max(0, int(round(fin * fps)) - int(round(inicio * fps))) if fin is not None else 10 ** 9
    pts, conf, cajas, frames = [], [], [], []
    previa = np.asarray(caja_inicial, float) if caja_inicial is not None else None
    perdidos = 0
    hist_prev, corte_s, difs, desplaz = None, None, [], 0
    try:
        return _seguir(cap, det, pose, fps, inicio, n_max, previa, cajas_por_fotograma, cada_det, progreso,
                       pts, conf, cajas, frames)
    finally:
        cap.release()


def _seguir(cap, det, pose, fps, inicio, n_max, previa, cajas_por_fotograma, cada_det, progreso, pts, conf, cajas, frames):
    perdidos = 0
    hist_prev, corte_s, difs, desplaz = None, None, [], 0
    for k in range(n_max):
        ok, img = cap.read()
        if not ok:
            break
        firma = histograma(img)
        if hist_prev is not None:
            difs.append(diferencia(hist_prev, firma))
        hist_prev = firma
        # ¿fue un corte la transición anterior (k-2 → k-1)? Se decide con un fotograma de retraso.
        if len(difs) >= 3 and es_corte(difs[-3], difs[-2], difs[-1]):
            kc = k - 1 - desplaz                                             # primer fotograma del plano nuevo (índice en las listas)
            if kc < 0.5 * fps:                                               # corte al empezar: arrancar tras él
                pts[:] = pts[kc:]; conf[:] = conf[kc:]; cajas[:] = cajas[kc:]; frames[:] = frames[kc:]
                if pts:                                                      # su pose se hizo siguiendo al plano viejo
                    pts[0] = np.full((NK, 2), np.nan, np.float32); conf[0] = np.zeros(NK, np.float32)
                previa = None if cajas_por_fotograma is None else previa
                inicio, n_max, desplaz = inicio + kc / fps, n_max - kc, desplaz + kc
            else:
                corte_s = inicio + kc / fps
                del pts[kc:], conf[kc:], cajas[kc:], frames[kc:]
                break
        frames.append(img)
        caja = None
        if cajas_por_fotograma is not None:
            caja = cajas_por_fotograma.get(k)
        else:
            # Caja desde la pose anterior (barata); el detector solo cada `cada_det` fotogramas o si se pierde.
            if previa is not None and pts and k % cada_det and perdidos == 0 and conf[-1].mean() > 0.3:
                caja = caja_de_puntos(pts[-1], conf[-1], img.shape)
            else:
                d = det(img)
                if len(d):
                    if previa is None:
                        caja = d[np.argmax((d[:, 2] - d[:, 0]) * (d[:, 3] - d[:, 1]))]
                    else:
                        ious = [_iou(previa, x) for x in d]
                        j = int(np.argmax(ious))
                        if ious[j] > 0.2:
                            caja = d[j]
                        elif perdidos < int(fps):                       # reenganche: centro cercano y tamaño parecido
                            cp = (previa[:2] + previa[2:4]) / 2; hp = previa[3] - previa[1]
                            dist = [np.linalg.norm((x[:2] + x[2:4]) / 2 - cp) / hp for x in d]
                            alt = [(x[3] - x[1]) / hp for x in d]
                            cand = [i for i in range(len(d)) if dist[i] < 0.5 * (1 + perdidos / 5) and 0.7 < alt[i] < 1.4]
                            if cand:
                                caja = d[min(cand, key=lambda i: dist[i])]
        if caja is None:
            perdidos += 1
            pts.append(np.full((NK, 2), np.nan, np.float32)); conf.append(np.zeros(NK, np.float32))
            cajas.append(np.full(4, np.nan)); continue
        perdidos = 0
        p, c = pose(img, caja)
        previa = np.asarray(caja[:4], float)
        pts.append(p); conf.append(c); cajas.append(previa)
        if progreso and k % 50 == 0:
            print(f"  fotograma {k}", flush=True)
    h, w = frames[0].shape[:2] if frames else (0, 0)
    return dict(pts=np.array(pts), conf=np.array(conf), cajas=np.array(cajas), fps=fps, w=w, h=h, frames=frames,
                inicio=inicio, corte_s=corte_s)
