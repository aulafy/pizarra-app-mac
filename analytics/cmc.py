"""Compensación del movimiento de cámara para el seguimiento (como el GMC de BoT-SORT).

ByteTrack empareja por solape (IoU) la caja predicha de cada track con las detecciones nuevas. Con una cámara que
gira (Veo, Reeplayer, operador en la grada) un jugador lejano de 20×45 px se desplaza en la imagen más que su propio
ancho entre dos fotogramas procesados: solape cero, el track se pierde y el nuevo tarda en confirmarse (mientras
tanto sus detecciones se descartan). En el Dia F11 (Reeplayer) llegaban 2 de 24 jugadores detectados en un
fotograma de barrido. Aquí se mide el movimiento del fondo entre fotogramas (flujo óptico con los jugadores tapados,
como analytics/stabilize.flow_pass) y se lleva el estado de cada track (posición, tamaño, velocidad) a la imagen
nueva antes de emparejar.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .stabilize import FLOW_W, MIN_INLIERS, overlay_mask


class CameraMotion:
    """Movimiento de cámara fotograma a fotograma (píxeles del anterior → actual, resolución completa)."""

    def __init__(self, video: Path, width: int, height: int):
        self.s = FLOW_W / width
        self.fh = int(round(height * self.s))
        self.S, self.Si = np.diag([self.s, self.s, 1.0]), np.diag([1 / self.s, 1 / self.s, 1.0])
        self.static = overlay_mask(video, FLOW_W, self.fh)
        self.prev = None
        self.prev_boxes = np.zeros((0, 4))

    def update(self, frame: np.ndarray, boxes: np.ndarray | None = None) -> tuple[np.ndarray, bool, int]:
        """(M, fiable, puntos). boxes: cajas de personas de ESTE fotograma (se tapan en el siguiente)."""
        M, good, ni, gray = self.flow(frame)
        self.commit(gray, boxes)
        return M, good, ni

    def commit(self, gray: np.ndarray, boxes: np.ndarray | None = None) -> None:
        """Guarda el fotograma y sus cajas para el siguiente flow(). Separado para calcular flow() en otro hilo
        mientras se detecta (solo necesita las cajas del fotograma ANTERIOR)."""
        self.prev = gray
        self.prev_boxes = np.zeros((0, 4)) if boxes is None else np.asarray(boxes, float).reshape(-1, 4)

    def flow(self, frame: np.ndarray) -> tuple[np.ndarray, bool, int, np.ndarray]:
        """(M, fiable, puntos, gris) sin cambiar el estado."""
        gray = cv2.cvtColor(cv2.resize(frame, (FLOW_W, self.fh)), cv2.COLOR_BGR2GRAY)
        M, good, ni = np.eye(3), False, 0
        if self.prev is not None:
            mask = np.where(self.static, 0, 255).astype(np.uint8)
            for b in self.prev_boxes:
                x1, y1, x2, y2 = (np.asarray(b) * self.s).astype(int)
                cv2.rectangle(mask, (x1 - 6, y1 - 10), (x2 + 6, y2 + 6), 0, -1)
            p0 = cv2.goodFeaturesToTrack(self.prev, maxCorners=600, qualityLevel=0.01, minDistance=7, mask=mask)
            if p0 is not None and len(p0) >= MIN_INLIERS:
                p1, st, _ = cv2.calcOpticalFlowPyrLK(self.prev, gray, p0, None, winSize=(21, 21), maxLevel=3)
                pb, st2, _ = cv2.calcOpticalFlowPyrLK(gray, self.prev, p1, None, winSize=(21, 21), maxLevel=3)
                fb = np.linalg.norm((pb - p0).reshape(-1, 2), axis=1)
                sel = (st.ravel() == 1) & (st2.ravel() == 1) & (fb < 0.5)
                if sel.sum() >= MIN_INLIERS:
                    Hs, msk = cv2.findHomography(p0[sel], p1[sel], cv2.RANSAC, 1.0)
                    if Hs is not None and msk.sum() >= MIN_INLIERS:
                        M, good, ni = self.Si @ Hs @ self.S, True, int(msk.sum())
        return M, good, ni, gray


def _jacobian(M: np.ndarray, x: float, y: float) -> tuple[np.ndarray, np.ndarray]:
    """Punto transformado y jacobiano 2×2 de la homografía M en (x, y)."""
    v = M @ np.array([x, y, 1.0])
    w = v[2]
    p = v[:2] / w
    J = (M[:2, :2] * w - np.outer(v[:2], M[2, :2])) / (w * w)
    return p, J


def compensate(tracker, M: np.ndarray) -> int:
    """Lleva el estado de Kalman de los tracks de un sv.ByteTrack (xyah + velocidades) con el movimiento de cámara M
    (píxeles del fotograma anterior → actual). Devuelve los tracks movidos."""
    if M is None or np.allclose(M, np.eye(3), atol=1e-6):
        return 0
    n = 0
    for t in list(tracker.tracked_tracks) + list(tracker.lost_tracks):
        if t.mean is None:
            continue
        cx, cy = float(t.mean[0]), float(t.mean[1])
        try:
            p, J = _jacobian(M, cx, cy)
        except (FloatingPointError, ZeroDivisionError):
            continue
        if not np.isfinite(p).all() or not np.isfinite(J).all():
            continue
        s = float(np.sqrt(abs(np.linalg.det(J))))
        if not 0.5 < s < 2.0:                            # medida absurda: mejor no tocar
            continue
        T = np.eye(8)
        T[0:2, 0:2] = J; T[4:6, 4:6] = J
        T[3, 3] = s; T[7, 7] = s
        t.mean = T @ t.mean
        t.mean[0:2] = p
        if t.covariance is not None:
            t.covariance = T @ t.covariance @ T.T
        n += 1
    return n
