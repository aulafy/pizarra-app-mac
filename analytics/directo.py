"""Imagen del fotograma por el que va el análisis, con lo que acaba de detectar (web/en-directo.html).

Aprovecha la detección del propio análisis: no pasa ningún modelo más. Una imagen cada 2 s como mucho, hecha en otro
hilo; si algo falla, el análisis sigue. serve.py borra los dos archivos al terminar."""
import json
import threading
import time
from pathlib import Path

import cv2

DATA = Path(__file__).resolve().parents[1] / "web" / "data"
COLOR = {0: (255, 255, 255), 1: (0, 215, 255), 2: (120, 230, 160), 3: (40, 40, 240)}    # balón, portero, jugador, árbitro (BGR)
CADA_S, ANCHO = 2.0, 1280


class Directo:
    def __init__(self, clip: str, fps: float, total: int, conf: float = 0.3, carpeta: Path = DATA):
        self.fps, self.total, self.conf = fps, max(1, total), conf
        self.img, self.js = carpeta / f"{clip}_live.jpg", carpeta / f"{clip}_live.json"
        self.ultima, self.hilo = 0.0, None

    def __call__(self, f: int, frame, d) -> None:
        if time.time() - self.ultima < CADA_S or (self.hilo and self.hilo.is_alive()):
            return
        self.ultima = time.time()
        cajas = [(tuple(map(float, b)), int(c)) for b, c, p in zip(d.xyxy, d.class_id, d.confidence) if p >= self.conf]
        self.hilo = threading.Thread(target=self._guardar, args=(f, frame.copy(), cajas), daemon=True)
        self.hilo.start()

    def _guardar(self, f: int, img, cajas: list) -> None:
        try:
            k = min(1.0, ANCHO / img.shape[1])
            if k < 1:
                img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
            n = {0: 0, 1: 0, 2: 0, 3: 0}
            for (x1, y1, x2, y2), c in cajas:
                n[c] = n.get(c, 0) + 1
                a, b = (int(x1 * k), int(y1 * k)), (int(x2 * k), int(y2 * k))
                if c == 0:
                    cv2.circle(img, ((a[0] + b[0]) // 2, (a[1] + b[1]) // 2), 8, COLOR[0], 2)
                else:
                    cv2.rectangle(img, a, b, COLOR.get(c, (200, 200, 200)), 2)
            ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if not ok:
                return
            for ruta, datos in ((self.img, jpg.tobytes()),
                                (self.js, json.dumps(dict(frame=f, time_s=round(f / self.fps, 2), progress=round(f / self.total, 4),
                                                          players=n[1] + n[2], referees=n[3], ball=n[0] > 0, at=time.time())).encode())):
                tmp = ruta.with_name(f".{ruta.name}.tmp"); tmp.write_bytes(datos); tmp.replace(ruta)
        except Exception as e:  # noqa: BLE001
            print(f"vista en directo: {e}", flush=True)
