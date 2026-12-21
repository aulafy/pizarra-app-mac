"""Banco de pruebas: jugadores que salen del plano y vuelven.

Toma la verdad de SoccerTrack v2 (cámara panorámica fija, identidades persistentes, CC BY 4.0) y simula encima una
cámara de aficionado que sigue el juego: una ventana de un tercio del ancho que va tras el centro de los jugadores.
Cada vez que un jugador sale de la ventana y vuelve recibe un tramo nuevo, como en Pizarra. Después se unen los
tramos con analytics/stitch.py y se mide:
  - reentradas recuperadas: huecos fuera del plano que se cierran con el mismo jugador;
  - uniones erróneas: uniones que juntan a dos personas distintas;
  - identidades por jugador.
Sin color (el banco no trae vídeo): es el caso difícil, compañeros de equipo con la misma camiseta.
Datos: SoccerTrack v2 (CC BY 4.0, huggingface.co/datasets/atomscott/soccertrack-v2), carpeta en PIZARRA_SOCCERTRACK.
Uso: python tools/eval_fuera_camara.py [--partidos 117092 ...] [--ancho 0.33] [--modo actual|nuevo]
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analytics import stitch as S  # noqa: E402

DATOS = Path(os.environ.get("PIZARRA_SOCCERTRACK", Path.home() / "claude/match-analytics/datasets/soccertrack-v2")) / "mot"
FPS = 25.0


def cargar(mid: str) -> pd.DataFrame:
    d = pd.read_csv(DATOS / f"{mid}.txt", header=None, usecols=range(6), names=["frame", "gt", "x", "y", "w", "h"])
    d["x1"], d["y1"], d["x2"], d["y2"] = d.x, d.y, d.x + d.w, d.y + d.h
    return d


def camara(d: pd.DataFrame, ancho: float, W: float) -> tuple[np.ndarray, float]:
    """Centro de la ventana por fotograma: sigue la media de los jugadores con inercia (~2 s) y velocidad limitada."""
    cx = d.assign(c=(d.x1 + d.x2) / 2).groupby("frame")["c"].mean()
    n = int(d.frame.max()) + 1
    obj = cx.reindex(range(n)).interpolate().bfill().ffill().to_numpy()
    w = ancho * W
    c = np.empty(n); c[0] = obj[0]
    vmax = 0.25 * w / FPS                                   # cruza un cuarto de ventana por segundo como mucho
    for t in range(1, n):
        c[t] = c[t - 1] + np.clip((obj[t] - c[t - 1]) / (2 * FPS) * 3, -vmax, vmax)
    return np.clip(c, w / 2, W - w / 2), w


def tramos(d: pd.DataFrame, c: np.ndarray, w: float) -> pd.DataFrame:
    """Recorta a la ventana y da un track_id nuevo a cada tramo continuo dentro del plano."""
    cx = (d.x1 + d.x2) / 2
    vis = (cx > c[d.frame] - w / 2 + 10) & (cx < c[d.frame] + w / 2 - 10)
    v = d[vis].sort_values(["gt", "frame"]).copy()
    nuevo = (v["gt"] != v["gt"].shift()) | (v.frame - v.frame.shift() > 1)
    v["track_id"] = nuevo.cumsum()
    v["cls"], v["team_vote"] = 0, 0
    return v


def evaluar(v: pd.DataFrame, mapping: dict[int, int]) -> dict:
    t = v.groupby("track_id").agg(gt=("gt", "first"), f0=("frame", "min"), f1=("frame", "max"), n=("frame", "size"))
    t = t[t["n"] >= S.MIN_FRAMES]
    t["chain"] = [mapping.get(i, i) for i in t.index]
    # reentradas: pares consecutivos del mismo jugador real
    ok = tot = 0
    for _, g in t.sort_values("f0").groupby("gt"):
        ch = g["chain"].to_numpy()
        tot += len(ch) - 1
        ok += int(np.sum(ch[1:] == ch[:-1]))
    # pureza: cada cadena debería ser un solo jugador
    malas = sum(int(g["gt"].nunique() > 1) for _, g in t.groupby("chain"))
    tramos_malos = sum(int((g["gt"] != g["gt"].mode().iloc[0]).sum()) for _, g in t.groupby("chain"))
    ids = t.groupby("gt")["chain"].nunique()
    return dict(tramos=len(t), jugadores=int(t["gt"].nunique()), reentradas=tot, recuperadas=ok,
                cadenas_mezcladas=malas, tramos_mal_unidos=tramos_malos, ids_por_jugador=round(float(ids.mean()), 2))


CACHE = Path(__file__).resolve().parents[1] / "output" / "banco_fuera_camara"


def color(v: pd.DataFrame, mid: str, ancho: float) -> tuple[dict, dict]:
    """Color de cada tramo con el mismo código que el análisis (stitch.sample_colors), guardado en output/."""
    f = CACHE / f"{mid}_{ancho:.2f}.pkl"
    if f.exists():
        cols = pd.read_pickle(f)
    else:
        cols = S.sample_colors(str(DATOS / "clips" / f"{mid}.mp4"), v, step=3)
        f.parent.mkdir(parents=True, exist_ok=True); cols.to_pickle(f)
    return S.appearance(cols), S.kit_groups(cols)


def unir_actual(v: pd.DataFrame, app: dict | None = None, kit: dict | None = None) -> dict[int, int]:
    n = int(v.frame.max()) + 1
    M = np.tile(np.eye(3), (n, 1, 1)); ok = np.ones(n, bool)          # cámara fija: posiciones ya globales
    ids = v.track_id.unique()
    if app is None:
        h = np.ones(8) / 4                                            # suma 2: parecido 1 (sin color)
        app = {int(i): (h, h) for i in ids}; kit = {int(i): 0 for i in ids}
    else:
        app = {**{int(i): (None, None) for i in ids}, **app}
    mapping, _ = S.stitch(v, M, ok, FPS, app, kit)
    return mapping


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--partidos", nargs="+", default=["117093", "132877"])     # validación de SoccerTrack
    ap.add_argument("--ancho", type=float, default=0.33)
    ap.add_argument("--modo", default="actual")
    a = ap.parse_args()
    unir = {"actual": unir_actual}
    try:
        from analytics import reentrada as RE
        unir["nuevo"] = RE.unir_banco
    except ImportError:
        pass
    filas = []
    for mid in a.partidos:
        d = cargar(mid)
        W = float(d.x2.max())
        c, w = camara(d, a.ancho, W)
        v = tramos(d, c, w)
        r = evaluar(v, unir[a.modo](v))
        r["partido"] = mid
        filas.append(r)
        print(r, flush=True)
    s = pd.DataFrame(filas).sum(numeric_only=True)
    print(f"TOTAL {a.modo}: recuperadas {int(s.recuperadas)}/{int(s.reentradas)} = {s.recuperadas / s.reentradas:.1%} · "
          f"tramos mal unidos {int(s.tramos_mal_unidos)} de {int(s.tramos)} · ids/jugador {s.ids_por_jugador / len(filas):.2f}")


if __name__ == "__main__":
    main()
