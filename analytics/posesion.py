"""Posesión que enseña la biblioteca: la misma cuenta que hacen el análisis y el informe (web/assets/common.js,
applyTrackRoles + reparto), con las correcciones de «Revisar equipos» y cuánto tiempo del vídeo cubre."""
import json
from functools import lru_cache
from pathlib import Path


def dudosa(meta: dict, ficha: dict | None = None) -> bool:
    """Dos formas de separar las equipaciones no se ponen de acuerdo, y el entrenador aún no lo ha comprobado."""
    agree = (meta.get("team_relabel") or {}).get("agree")
    return agree is not None and agree < 0.5 and not (ficha or {}).get("teams_checked")


REPARTO_MIN = 0.1          # POSS_MIN y STYLE_MIN en web/assets/common.js
ESTILO_MIN = 0.5


def estilo(r: dict) -> bool:
    """¿Se pueden dar dominio territorial, entradas y presión? Igual que styleShown en web/assets/common.js."""
    return not r["teams_doubtful"] and r["possession_share"] >= ESTILO_MIN


def contar(tracks: list, possession: list) -> dict:
    n = [0] * len(tracks)
    for i in possession:
        if i is not None and i >= 0:
            n[i] += 1
    return dict(frames=len(possession), tramos=[(t["label"], t.get("team"), k) for t, k in zip(tracks, n) if k])


def resumen(c: dict, meta: dict, ficha: dict | None = None) -> dict:
    """Campos de la ficha del partido. Sin equipos fiables o sin tiempo asignado no hay reparto, en vez de un 0 %."""
    roles, s = (ficha or {}).get("track_roles") or {}, {"A": 0, "B": 0}
    for label, team, k in c["tramos"]:
        r = roles.get(label)
        team = r if r in ("A", "B") else None if r in ("REF", "X") else team
        if team in s:
            s[team] += k
    total, duda = s["A"] + s["B"], dudosa(meta, ficha)
    pct = None if duda or total < REPARTO_MIN * c["frames"] or not total else {k: round(100 * v / total, 4) for k, v in s.items()}
    return dict(possession=pct, possession_share=round(total / max(1, c["frames"]), 4), teams_doubtful=duda)


@lru_cache(maxsize=64)
def _leido(ruta: str, _mtime: int) -> tuple:
    d = json.loads(Path(ruta).read_text())
    return contar(d["tracks"], d["possession"]), {"team_relabel": d["meta"].get("team_relabel")}


def de_archivo(ruta: Path, ficha: dict) -> dict:
    return resumen(*_leido(str(ruta), ruta.stat().st_mtime_ns), ficha)
