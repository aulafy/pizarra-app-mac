"""¿El vídeo sirve para analizar el partido? Un plano cercano (cámara en mano o a ras de campo, como un móvil en la
banda) no deja ver líneas ni a la mayoría de jugadores: la calibración y las métricas salen mal hagan lo que hagan.

Señal: altura mediana de las cajas de jugador respecto al alto de la imagen. En los vídeos útiles (cámara alta, Veo
o Reeplayer, TV) está entre 0,045 y 0,075; en el plano cercano de prueba (000b), 0,10. Umbral: 0,09.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

UMBRAL_CERCANO = 0.09
# Antes de analizar se mira cuánta gente se ve en MUESTRAS fotogramas repartidos (mediana). Medido así en 11 vídeos: los
# cercanos enseñan 1,5 y 5 personas; los útiles, de 12 a 30. La altura no separa tan bien con tan pocas muestras.
MUESTRAS, PARTE_MINIMA = 40, 0.4        # mínimo: el 40 % de los jugadores de los dos equipos (8,8 en fútbol 11; 6,4 en fútbol 8)


class EncuadreCercano(RuntimeError):
    """El plano es demasiado cercano: se dice antes de gastar una hora de análisis."""


def encuadre(dets: pd.DataFrame, alto: int) -> dict:
    if not len(dets) or "y1" not in dets:
        return dict(altura_jugador=None, cercano=False)
    h = float(((dets["y2"] - dets["y1"]) / alto).median())
    return dict(altura_jugador=round(h, 3), cercano=bool(h >= UMBRAL_CERCANO))


def previo(leer, contar, frames: int) -> float | None:
    """Personas a la vista (mediana) en MUESTRAS fotogramas repartidos. `leer(f)`: imagen o None; `contar(imagen)`: cuántas.
    None si no se pudo leer ni la mitad (no se puede decir nada)."""
    fs = sorted({int((i + 0.5) * frames / MUESTRAS) for i in range(MUESTRAS)})
    n = [contar(im) for im in map(leer, fs) if im is not None]
    return float(np.median(n)) if len(n) >= len(fs) / 2 else None


def insuficiente(personas: float | None, jugadores: int) -> bool:
    """`jugadores`: los de un equipo."""
    return personas is not None and personas < PARTE_MINIMA * 2 * jugadores
