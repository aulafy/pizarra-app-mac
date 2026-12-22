"""La misma persona con dos recuadros a la vez: cuenta dos veces en los jugadores, los metros y la forma del equipo.

Pasa entre el 0,2 y el 2 % de las detecciones en 7 vídeos: dos seguimientos se quedan sobre el mismo jugador con recuadros casi
iguales, o uno coge solo las piernas o solo el tronco. Se quita el del seguimiento más corto. Dos jugadores de verdad casi nunca coinciden tanto:
el de detrás se ve a un lado o más arriba, porque sus pies están más lejos."""
from __future__ import annotations

import numpy as np
import pandas as pd

IGUALES = 0.85                 # superposición (intersección entre unión) de dos recuadros de la misma persona
DENTRO, PIES, CENTRO = 0.9, 0.08, 0.2   # o uno dentro del otro, con los pies a la misma altura y centrado (en altos y anchos del mayor)
MISMO_ANCHO = 0.8
TROZO = 4000                   # fotogramas por vuelta, para no llenar la memoria en un partido entero


def quita_dobles(dets: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """(detecciones sin repetidos, cuántas se han quitado)."""
    if not len(dets):
        return dets, 0
    largo = dets["track_id"].map(dets["track_id"].value_counts()).fillna(0).to_numpy()
    b = pd.DataFrame(dict(f=dets["frame"].to_numpy(), n=np.arange(len(dets)), l=largo,
                          **{k: dets[k].to_numpy(float) for k in ("x1", "y1", "x2", "y2")}))
    fuera = np.zeros(len(dets), bool)
    for _, g in b.groupby(b["f"] // TROZO):
        p = g.merge(g, on="f", suffixes=("", "_"))
        p = p[p["n"] < p["n_"]]
        w = np.minimum(p.x2, p.x2_) - np.maximum(p.x1, p.x1_)
        h = np.minimum(p.y2, p.y2_) - np.maximum(p.y1, p.y1_)
        p, i = p[(w > 0) & (h > 0)], (w * h)[(w > 0) & (h > 0)]
        a, a_ = (p.x2 - p.x1) * (p.y2 - p.y1), (p.x2_ - p.x1_) * (p.y2_ - p.y1_)
        alto, ancho = np.maximum(p.y2 - p.y1, p.y2_ - p.y1_), np.maximum(p.x2 - p.x1, p.x2_ - p.x1_)
        iguales = i / (a + a_ - i) > IGUALES
        dentro = (i / np.minimum(a, a_) > DENTRO) & (abs(p.x1 + p.x2 - p.x1_ - p.x2_) / 2 < CENTRO * ancho)
        # solo las piernas, o cortado por abajo: igual de ancho (un jugador más lejano, con la cabeza a la misma altura, es más estrecho)
        estrecho = np.minimum(p.x2 - p.x1, p.x2_ - p.x1_) / ancho
        dentro &= (abs(p.y2 - p.y2_) < PIES * alto) | ((abs(p.y1 - p.y1_) < PIES * alto) & (estrecho > MISMO_ANCHO))
        q = p[iguales | dentro]
        # iguales: se queda el seguimiento largo; uno dentro del otro: el recuadro entero
        a, a_ = a[q.index], a_[q.index]
        primero = np.where(iguales[q.index], q.l >= q.l_, a >= a_)
        fuera[np.where(primero, q.n_, q.n).astype(int)] = True
    return (dets[~fuera].reset_index(drop=True), int(fuera.sum())) if fuera.any() else (dets, 0)


ANCHO, BAJO, CASI = 0.75, 0.65, 0.7


def quita_no_personas(dets: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """(detecciones sin focos, vallas, perros, balones ni gente sentada, cuántos seguimientos se han quitado). Un seguimiento se va
    si en más del 70 % de sus fotogramas el recuadro es casi tan ancho como alto y mide menos de dos tercios que la gente de
    alrededor. Un jugador en el suelo o que se lanza lo es un rato, no casi siempre."""
    if not len(dets):
        return dets, 0
    w, h = dets["x2"] - dets["x1"], dets["y2"] - dets["y1"]
    raro = (w > ANCHO * h) & (h < BAJO * h.groupby(dets["frame"]).transform("median"))
    parte = raro.groupby(dets["track_id"]).mean()
    malos = parte.index[parte > CASI]
    return (dets[~dets["track_id"].isin(malos)].reset_index(drop=True), len(malos)) if len(malos) else (dets, 0)
