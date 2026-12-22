"""Cuánto le queda a un análisis, según lo que tardaron los anteriores en este Mac.

Cada análisis terminado apunta los segundos de cada tramo (convertir, detectar, buscar el balón…) por segundo de vídeo.
Lo que queda = lo que le falta al tramo actual (a la velocidad que lleva) + lo que suelen tardar los siguientes. Sin
historial se usan los tiempos medidos en un Mac de referencia, ajustados a la velocidad que se ve en la detección.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from statistics import median

# segundos de trabajo por segundo de vídeo, medidos con un partido de 10 min en un Mac M4 de 24 GB a batería (enchufado puede ir más rápido; se ajusta solo). El orden es el del análisis.
REF = {"transcode": 0.01, "teams": 0.5, "analysis": 5.0, "Buscando el balón con zoom": 1.4, "Siguiendo el movimiento de la cámara": 0.0,
       "Separando los equipos": 0.1, "Uniendo los tramos de cada jugador": 0.0, "Calibrando el campo automáticamente": 0.35,
       "Calculando posiciones y métricas": 0.0, "Detectando momentos tácticos": 0.0, "Leyendo el marcador": 0.0,
       "Buscando las alineaciones": 0.0, "Puestos, dibujo y estilo de juego": 0.0, "calibrate": 0.0, "recompute": 0.0, "export": 0.1}
TOPE = {"teams": 300.0}                                    # aprende las camisetas con un número fijo de fotogramas: de 5 min en adelante tarda igual
ORDEN = list(REF)
GUARDAR = 5                                                # análisis que se recuerdan


def leer(f: Path) -> list[dict]:
    try:
        d = json.loads(f.read_text())
        return [x for x in d if isinstance(x, dict) and x.get("video", 0) > 0 and isinstance(x.get("tramos"), dict)]
    except (OSError, ValueError, TypeError, AttributeError):
        return []


def _segundos(tramo: str, video: float) -> float:
    return min(video, TOPE.get(tramo, video))


def ritmos(hist: list[dict]) -> dict[str, float]:
    """Segundos de trabajo por segundo de vídeo en cada tramo. Uno que no siempre se hace cuenta como 0 cuando falta."""
    return {k: median(h["tramos"].get(k, 0) / _segundos(k, h["video"]) for h in hist) for k in ORDEN} if hist else dict(REF)


def queda(hist: list[dict], video: float, hechos: dict[str, float], tramo: str, frac: float, lleva: float) -> float | None:
    """Segundos que faltan. `hechos`: lo que tardó cada tramo ya terminado; `lleva`: lo que lleva el actual."""
    if tramo not in REF or video <= 0:
        return None
    r, factor = ritmos(hist), 1.0
    if not hist:                                           # otro Mac: lo que tarda de más o de menos en detectar vale para el resto
        t = hechos.get("analysis") or (lleva / frac if tramo == "analysis" and frac >= 0.03 else 0)
        factor = min(5.0, max(0.2, t / (REF["analysis"] * video))) if t else 1.0
    previsto = r[tramo] * _segundos(tramo, video) * factor
    if frac >= 0.05 and lleva >= 5:                        # a la velocidad que lleva; al principio pesa más lo previsto
        vivo, w = lleva / frac, min(1.0, frac / 0.3)
        actual = (w * vivo + (1 - w) * max(previsto, lleva)) - lleva
    else:
        actual = max(previsto - lleva, 0.1 * previsto)
    luego = sum(r[k] * _segundos(k, video) * factor for k in ORDEN[ORDEN.index(tramo) + 1:] if k not in hechos)
    return max(0.0, actual) + luego


class Cronometro:
    """Mide los tramos del trabajo en marcha."""

    def __init__(self, archivo: Path, video: float, reloj=time.time):
        self.f, self.video, self.reloj = archivo, video, reloj
        self.hist, self.hechos, self.tramo, self.t0 = leer(archivo), {}, None, reloj()
        self.reanudado, self.desde = False, None           # sigue uno cortado: lo ya hecho no lo midió este reloj

    def paso(self, tramo: str, frac: float) -> float | None:
        ahora = self.reloj()
        if tramo != self.tramo:
            if self.tramo:
                self.hechos[self.tramo] = self.hechos.get(self.tramo, 0) + ahora - self.t0
            self.tramo, self.t0 = tramo, ahora
        lleva = ahora - self.t0
        if self.reanudado and tramo == "analysis":
            if self.desde is None and frac > 0:
                self.desde, self.t0, lleva = frac, ahora, 0.0
            hecho = frac - (self.desde or 0)
            # lo que habría tardado hasta aquí: a la velocidad de ahora o, recién reanudado, a la de otras veces
            lleva = lleva * frac / hecho if hecho >= 0.01 else ritmos(self.hist)["analysis"] * self.video * frac
        return queda(self.hist, self.video, self.hechos, tramo, frac, lleva)

    def fin(self) -> None:
        """El análisis ha terminado bien: se apunta para los siguientes."""
        self.paso("", 0)
        if self.video > 0 and not self.reanudado:          # con el tiempo a medias engañaría a los siguientes
            tmp = self.f.with_suffix(".tmp")
            tmp.write_text(json.dumps([*self.hist, dict(video=round(self.video, 1), tramos={k: round(v, 1) for k, v in self.hechos.items() if k in REF})][-GUARDAR:]))
            tmp.replace(self.f)
