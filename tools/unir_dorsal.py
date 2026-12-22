"""Unir los tramos de un mismo jugador por su dorsal leído (después de stitch.py y tools/read_numbers.py).

En vídeo amateur con cámara que se mueve, un jugador sale de plano y vuelve muchos segundos después con otro id:
stitch.py solo une huecos cortos (MAX_GAP_S). Si en dos tramos se leyó el MISMO dorsal confirmado (al menos dos
recortes de acuerdo y ninguno en contra) y con el mismo equipo, son el mismo jugador: se les da un id.

Salvaguardas contra lecturas equivocadas:
- solo lecturas confirmadas (agree ≥ 2, others == 0);
- un tramo con dos dorsales confirmados distintos no se une con nadie (puede juntar a dos jugadores);
- dos tramos que coinciden en el tiempo (más de MAX_SOLAPE fotogramas a la vez) no se unen: serían dos personas.

Reescribe detections.csv (track_id; guarda el anterior en track_id_predorsal) y los tid de numbers.json.
Uso: .venv/bin/python tools/unir_dorsal.py <partido> [--video V] [--dry-run]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MAX_SOLAPE = 5          # fotogramas a la vez que se toleran siempre (dobles detecciones al cruzarse)
SOLAPE_FRAC = 0.03      # o hasta este tanto del tramo más corto
MAX_COLOR = 14         # distancia máxima en el plano a*b* (Lab de OpenCV) entre camisetas para unir dos tramos


def color_camiseta(video: str, dets: pd.DataFrame, tids, frames_de: dict | None = None) -> dict[int, tuple[float, float]]:
    """(a*, b*) medianos (Lab)  del pecho de cada tramo, en sus 5 recuadros más grandes. El equipo guardado en
    el tramo no basta: en 7ec8 juntaba un amarillo y un rojo con el mismo dorsal."""
    import cv2
    import numpy as np
    cap = cv2.VideoCapture(video); out = {}
    for t in tids:
        g = dets[dets.track_id == t]
        if frames_de and frames_de.get(t):                       # donde se leyó el dorsal: ese es el jugador que se une
            g2 = g[g.frame.isin(frames_de[t])]
            g = g2 if len(g2) else g
        g = g.loc[(g.y2 - g.y1).sort_values(ascending=False).index[:5]]
        hs = []
        for _, b in g.iterrows():
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(b.frame)); ok, im = cap.read()
            if not ok:
                continue
            h = b.y2 - b.y1; w = b.x2 - b.x1
            c = im[int(b.y1 + 0.2 * h):int(b.y1 + 0.5 * h), int(b.x1 + 0.25 * w):int(b.x1 + 0.75 * w)]
            if c.size == 0:
                continue
            hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV).reshape(-1, 3)
            lab = cv2.cvtColor(c, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(float)
            sel = (hsv[:, 1] > 60) & (hsv[:, 2] > 50)                # sin césped oscuro ni sombras grises
            if sel.sum() > 10:
                hs.append((float(np.median(lab[sel, 1])), float(np.median(lab[sel, 2])), None))
            elif len(lab) > 10:                                  # camiseta blanca, gris o negra: sin saturación;
                hs.append((float(np.median(lab[:, 1])), float(np.median(lab[:, 2])), float(np.median(lab[:, 0]))))
        if hs:                                                   # el brillo (L) separa blanco de negro
            neutra = sum(x[2] is not None for x in hs) * 2 > len(hs)
            hs = [x for x in hs if (x[2] is not None) == neutra]
            out[t] = (float(np.median([x[0] for x in hs])), float(np.median([x[1] for x in hs])),
                      float(np.median([x[2] for x in hs])) if neutra else None)
    return out


def _dist(a: tuple, b: tuple) -> float:
    if (a[2] is None) != (b[2] is None):
        return 99.0                                              # una de color y otra neutra: equipos distintos
    d = ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5
    return float(d + (0.3 * abs(a[2] - b[2]) if a[2] is not None else 0))


def _num(w) -> int | None:
    """El dorsal de una ventana como entero, o None si falta o no es un número."""
    try:
        n = float(w.get("num"))
    except (TypeError, ValueError):
        return None
    return int(n) if n == n else None


def confirmada(w) -> bool:
    """Dorsal confirmado por el lector propio (2+ lecturas de acuerdo, ninguna en contra), o desempatado por el
    segundo lector (Molmo3, tools/desempate_molmo.py) con 2+ lecturas suyas de ese mismo número y ninguna en contra."""
    n = _num(w)
    if n is None:
        return False
    if w.get("agree", 0) >= 2 and w.get("others", 0) == 0:
        return True
    seg = w.get("segundo") or []
    return (w.get("src") == "molmo3" and w.get("agree2", 0) >= 2 and "others2" in w and w.get("others2") == 0
            and sum(r == n for r in seg) >= 2)


def cortar(dets: pd.DataFrame, nums: dict) -> int:
    """Un tramo con dos dorsales confirmados distintos junta a dos jugadores (stitch.py o ByteTrack los cruzó). Si las
    lecturas no se intercalan (7, 7, 10, 10 y no 7, 10, 7), se corta en el punto medio entre la última lectura de un
    dorsal y la primera del otro; cada trozo recibe un id nuevo y las ventanas de numbers.json pasan a su trozo.
    Cambia dets y nums en su sitio; devuelve los cortes hechos."""
    por_tid = defaultdict(list)
    for k, w in nums.items():
        if confirmada(w):
            por_tid[int(w["tid"])].append((int(w["f0"]), int(w["f1"]), _num(w), k))
    if not por_tid or dets["track_id"].dropna().empty:
        return 0
    nuevo = int(dets["track_id"].max()) + 1
    cortes = 0
    for t, ws in por_tid.items():
        if len({n for *_, n, _ in ws}) < 2:
            continue
        ws.sort()
        serie = [ws[0][2]] + [b[2] for a, b in zip(ws, ws[1:]) if b[2] != a[2]]
        if len(serie) != len(set(serie)):
            continue                                             # se intercalan: no se sabe dónde cortar
        limites = [(a[1] + b[0]) // 2 for a, b in zip(ws, ws[1:]) if b[2] != a[2]]
        sel = dets["track_id"] == t
        ids = [t] + list(range(nuevo, nuevo + len(limites)))
        nuevo += len(limites)
        tramo = sum((dets.loc[sel, "frame"] > L).astype(int) for L in limites)
        dets.loc[sel, "track_id"] = [ids[i] for i in tramo]
        for k, w in nums.items():
            if int(w["tid"]) == t:
                w["tid"] = ids[sum(int(w["f0"]) > L for L in limites)]
        cortes += len(limites)
    return cortes


def grupos(dets: pd.DataFrame, nums: dict, video: str | None = None) -> tuple[dict[int, int], dict]:
    conf = defaultdict(set)                                      # tid -> {(equipo, dorsal)}
    fr_lect = defaultdict(list)                                  # tid -> fotogramas de las lecturas confirmadas
    for w in nums.values():
        if w.get("team") not in ("A", "B") or not confirmada(w):
            continue
        n = _num(w)
        # confirmada por el lector propio, o desempatada por el segundo lector (Molmo3) con sus lecturas de acuerdo
        # (tools/desempate_molmo.py): ahí el propio tenía lecturas en contra, por eso no valía la regla de siempre
        propio = w.get("agree", 0) >= 2 and w.get("others", 0) == 0
        segundo = w.get("src") == "molmo3" and w.get("agree2", 0) >= 2 and w.get("others2", 0) == 0
        conf[int(w["tid"])].add((w["team"], n))
        lect = w.get("segundo") if segundo and not propio else w.get("reads", [])
        fr_lect[int(w["tid"])] += [int(f) for f, r in zip(w.get("fr", []), lect or []) if r == n]
    dudosos = {t for t, s in conf.items() if len({n for _, n in s}) > 1}
    frames = {t: set(g) for t, g in dets.groupby("track_id")["frame"]}
    por_dorsal = defaultdict(list)
    for t, s in conf.items():
        if t not in dudosos and t in frames:
            por_dorsal[next(iter(s))[1] if video else next(iter(s))].append(t)               # por número: el equipo del tramo falla a veces;
                                                                 # la camiseta (color) separa los equipos
    col = color_camiseta(video, dets, [t for ts in por_dorsal.values() for t in ts], fr_lect) if video else {}
    mapping, rechazos = {}, 0
    for key, tids in por_dorsal.items():
        tids.sort(key=lambda t: min(frames[t]))
        grupo_fr: list[set] = []
        grupo_ids: list[list[int]] = []
        for t in tids:                                           # al primer grupo con el que no coincide en el tiempo
            for gi, fr in enumerate(grupo_fr):
                c0, c1 = col.get(grupo_ids[gi][0]), col.get(t)
                if video and (c0 is None or c1 is None or _dist(c0, c1) > MAX_COLOR):
                    continue                                     # otro color de camiseta (o no se pudo medir)
                if len(fr & frames[t]) <= max(MAX_SOLAPE, SOLAPE_FRAC * min(len(fr), len(frames[t]))):
                    fr |= frames[t]; grupo_ids[gi].append(t); break
            else:
                grupo_fr.append(set(frames[t])); grupo_ids.append([t])
        rechazos += len(grupo_ids) - 1
        for ids in grupo_ids:
            for t in ids[1:]:
                mapping[t] = ids[0]
    diag = dict(tramos_con_dorsal=len(conf), dudosos=len(dudosos), dorsales=len(por_dorsal),
                uniones=len(mapping), grupos_por_solape=rechazos)
    return mapping, diag


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("clip"); p.add_argument("--video"); p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    out = ROOT / "output" / a.clip
    dets = pd.read_csv(out / "detections.csv")
    nums = json.loads((out / "numbers.json").read_text())
    meta = json.loads((out / "meta.json").read_text())
    vp = a.video or meta.get("video_path")
    vp = str(vp if Path(vp).is_absolute() else ROOT / vp)
    if "track_id_predorsal" not in dets:
        dets["track_id_predorsal"] = dets["track_id"]
    n_cortes = cortar(dets, nums)
    mapping, diag = grupos(dets, nums, vp)
    diag["cortes_por_dorsal"] = n_cortes
    print("Unión por dorsal:", diag)
    if a.dry_run or not (mapping or n_cortes):
        return
    dets["track_id"] = dets["track_id"].map(lambda t: mapping.get(t, t))
    votes = dets.dropna(subset=["team_vote"]).groupby("track_id")["team_vote"].agg(lambda v: v.mode().iloc[0])
    dets["team_vote"] = dets["track_id"].map(votes)
    dets.to_csv(out / "detections.csv", index=False)
    for w in nums.values():
        w["tid"] = mapping.get(int(w["tid"]), int(w["tid"]))
    (out / "numbers.json").write_text(json.dumps(nums))
    meta["union_dorsal"] = diag
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=float))
    if a.video:
        subprocess.run([sys.executable, "analyze.py", a.video, "--reuse"], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
        subprocess.run([sys.executable, "export_web.py", a.clip, "--video", a.video], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
