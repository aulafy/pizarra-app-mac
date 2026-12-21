"""Nombres puestos a mano que sobreviven a un nuevo análisis.

La ficha guarda los nombres por etiqueta de jugador («A14»), y al volver a analizar (otra calibración, tramos unidos)
las etiquetas pasan a ser de otros jugadores: el nombre acabaría en otro. Por eso cada nombre se guarda con un
recuadro de referencia ([fotograma, x1, y1, x2, y2], partido.js) y al exportar se vuelve a poner en el jugador que
esté en ese sitio en ese fotograma (o en los cercanos). Si nadie encaja, el nombre se aparta (players_lost) en vez de
quedarse en otro jugador.
"""
from __future__ import annotations

IOU_MIN = 0.3
SEARCH = 15            # fotogramas alrededor del de referencia


def iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def find_label(ref: list, boxes: list, tracks: list) -> str | None:
    """Etiqueta del track cuyo recuadro coincide con el de referencia (en ese fotograma o en los más cercanos)."""
    f, box = int(ref[0]), [float(v) for v in ref[1:5]]
    for d in range(SEARCH + 1):
        for g in ((f,) if d == 0 else (f - d, f + d)):
            if not 0 <= g < len(boxes):
                continue
            best, best_iou = None, IOU_MIN
            for b in boxes[g] or []:
                if b[0] < 0 or b[0] >= len(tracks):
                    continue
                v = iou(box, b[1:5])
                if v >= best_iou:
                    best, best_iou = tracks[b[0]].get("label"), v
            if best:
                return best
    return None


def remap(players: dict, refs: dict, boxes: list, tracks: list) -> tuple[dict, dict, dict, list]:
    """(players, players_ref, apartados, cambios). Los nombres sin recuadro de referencia se dejan como están."""
    out, out_ref, lost, changes = {}, {}, {}, []
    for lab, name in (players or {}).items():
        ref = (refs or {}).get(lab)
        if not ref:
            out[lab] = name; continue
        new = find_label(ref, boxes, tracks)
        if new is None:
            lost[lab] = dict(name=name, ref=ref); changes.append((lab, None, name)); continue
        if new in out and out[new] != name:                # dos nombres al mismo jugador: el primero se queda
            lost[lab] = dict(name=name, ref=ref); changes.append((lab, None, name)); continue
        out[new] = name; out_ref[new] = ref
        if new != lab:
            changes.append((lab, new, name))
    return out, out_ref, lost, changes


def remap_parejas(parejas: list, refs: dict, boxes: list, tracks: list) -> tuple[list, dict]:
    """(fix_no, fix_no_ref). Cada pareja «A7|A12» lleva los recuadros de los dos jugadores por los que se preguntó."""
    out, out_ref = [], {}
    for par in parejas:
        ref = refs.get(par)
        if not ref:
            out.append(par); continue
        a, b = (find_label(x, boxes, tracks) for x in ref)
        nuevo = f"{a}|{b}" if a and b and a != b else par   # sin sitio claro: se conserva como estaba
        if nuevo not in out:
            out.append(nuevo)
        out_ref[nuevo] = ref
    return out, out_ref


def remap_momentos(votos: dict, moments: list, fps: float, margen_s: float = 1.0) -> dict:
    """Votos {«tipo-equipo-fotograma»: ok|ko}: si el momento ha cambiado de inicio, pasan al más cercano del mismo tipo
    y equipo a menos de margen_s. Los que no encuentran el suyo se conservan: puede volver en otro análisis."""
    ids = {m["id"] for m in moments}
    out = {k: v for k, v in votos.items() if k in ids}
    for k, v in votos.items():
        if k in ids:
            continue
        tipo, equipo, f = (k.rsplit("-", 2) + ["", ""])[:3]
        cerca = [(abs(m["start"] - int(f)), m["id"]) for m in moments
                 if f.isdigit() and m["type"] == tipo and m["team"] == equipo and m["id"] not in out]
        d, nuevo = min(cerca, default=(None, None))
        out[nuevo if d is not None and d <= margen_s * fps else k] = v
    return out
