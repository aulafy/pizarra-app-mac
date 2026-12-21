"""fuse_persons: descarta cajas de RF-DETR más anchas que altas (coches) salvo que el detector de fútbol las vea."""
import sys
from pathlib import Path

import numpy as np
import supervision as sv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analytics import pipeline as P  # noqa: E402


def test_coche_fuera_jugador_dentro():
    yolo = sv.Detections(xyxy=np.array([[100, 100, 120, 160.0]]), confidence=np.array([0.9]), class_id=np.array([P.PLAYER]))
    rf = np.array([[100, 100, 120, 160, 0.9],          # jugador
                   [300, 100, 380, 140, 0.8],          # coche: ancho
                   [500, 200, 560, 230, 0.7]])         # ancho y sin caja de fútbol: fuera
    d = P.fuse_persons(yolo, rf)
    assert len(d) == 1 and d.xyxy[0, 0] == 100


def test_jugador_en_el_suelo_visto_por_los_dos():
    yolo = sv.Detections(xyxy=np.array([[300, 100, 380, 140.0]]), confidence=np.array([0.6]), class_id=np.array([P.PLAYER]))
    d = P.fuse_persons(yolo, np.array([[300, 100, 380, 140, 0.8]]))
    assert len(d) == 1


if __name__ == "__main__":
    test_coche_fuera_jugador_dentro(); test_jugador_en_el_suelo_visto_por_los_dos(); print("ok")
