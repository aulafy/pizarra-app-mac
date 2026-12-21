"""Capa de datos para entrenadores sobre un análisis ya calculado: puestos y dibujo (roles), estilo de juego
(teamstats), y el puesto de cada jugador en momentos, pases y pérdidas. La usa analyze.py y también
tools/coach_refresh.py para regenerarla en segundos sin recalcular todo el partido.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def enrich(out: Path, tracks: pd.DataFrame, ball: pd.DataFrame, possession: pd.DataFrame, events: pd.DataFrame,
           moments: list, thresholds: dict, meta: dict, pitch) -> dict:
    """Escribe roles.json, roles_frames.csv, team_style.json y actualiza moments.json y events.csv.
    Devuelve lo que se añade al resumen."""
    from . import partes, roles as roles_mod, teamstats
    partes.poner(meta)
    fps = meta["fps"]
    try:
        rl = roles_mod.detect(tracks, possession, fps, pitch)
    except Exception as e:  # noqa: BLE001
        rl = {"error": str(e)[:200]}
    assign = rl.pop("_assign", []) if isinstance(rl, dict) else []
    halftime = rl.pop("_halftime_frame", None) if isinstance(rl, dict) else None
    if partes.cambio() is not None:                        # lo dicen los vídeos, aunque no se hayan podido sacar los puestos
        halftime = partes.cambio()
    if isinstance(rl, dict):
        rl["halftime_frame"] = halftime                    # cambio de campo de los equipos (descanso), si se vio
    # nombres de los puestos con la alineación del grafismo de la retransmisión (si se leyó y se sabe qué equipo es cuál)
    try:
        lp = out / "lineups.json"
        sb = meta.get("scoreboard") or {}
        if lp.exists() and sb.get("abbr") and sb.get("left_is") and isinstance(rl, dict):
            from . import lineups as _lu
            lu = json.loads(lp.read_text())
            other = "B" if sb["left_is"] == "A" else "A"
            lteams = lu.get("teams", [])
            pick = {k: next((t for t in lteams if _lu.abbr_matches(ab, t["title"])), None)
                    for k, ab in ((sb["left_is"], sb["abbr"][0]), (other, sb["abbr"][1]))}
            # si solo una abreviatura encaja con un título (WHU no está en «WEST HAM»), la otra alineación es del otro
            if len(lteams) == 2 and sum(v is not None for v in pick.values()) == 1:
                k_ok = next(k for k, v in pick.items() if v is not None)
                k_no = next(k for k, v in pick.items() if v is None)
                pick[k_no] = next(t for t in lteams if t is not pick[k_ok])
            for k, t in pick.items():
                if t and isinstance(rl.get(k), dict) and rl[k].get("available"):
                    names = _lu.assign_to_roles(t, rl[k]["roles"])
                    if names:
                        rl[k]["lineup_names"] = names
                        rl[k]["lineup_team"] = t["title"]
                        gk = next((p for p in t["players"] if p.get("gk")), None)
                        if gk:
                            rl[k]["lineup_gk"] = f"{gk['num']} {gk['name']}"
    except Exception as e:  # noqa: BLE001
        print(f"alineaciones: {e}"[:200], flush=True)
    (out / "roles.json").write_text(json.dumps(rl, ensure_ascii=False, default=float))
    if assign:                                              # puesto de cada jugador en cada instante muestreado
        ra = pd.DataFrame(assign, columns=["frame", "team", "track_id", "role"])
        ra.to_csv(out / "roles_frames.csv", index=False)
        lab2tid = tracks.drop_duplicates("label").set_index("label")["track_id"].to_dict()
        by_tid = {t: g.sort_values("frame") for t, g in ra.groupby("track_id")}

        def role_at(lab, f, tol_s):
            g = by_tid.get(lab2tid.get(lab))
            if g is None or not len(g):
                return None
            i = int(np.argmin(np.abs(g["frame"].to_numpy() - f)))
            return g["role"].iloc[i] if abs(int(g["frame"].iloc[i]) - f) <= tol_s * fps else None
        for mo in moments:                                  # "el lateral izquierdo" en vez de "A335"
            labs = set(mo.get("players") or []) | {v for v in (mo.get("extra") or {}).values() if isinstance(v, str)}
            pr = {lab: r for lab in labs if (r := role_at(lab, mo["start"], 10))}
            if pr:
                mo["player_roles"] = pr
        (out / "moments.json").write_text(json.dumps({"thresholds": thresholds, "moments": moments},
                                                     indent=1, ensure_ascii=False, default=float))
        if len(events):                                     # red de pases por puestos
            ev = events.copy()
            ev["from_role"] = [role_at(a, f, 5) for a, f in zip(ev["from_label"], ev["frame"])]
            ev["to_role"] = [role_at(b, f, 5) for b, f in zip(ev["to_label"], ev["frame"])]
            ev.to_csv(out / "events.csv", index=False)
    try:
        ts = teamstats.compute(tracks, ball, possession, events, fps, pitch)
    except Exception as e:  # noqa: BLE001
        ts = {"error": str(e)[:200]}
    # pases con geometría (progresivos, al último tercio, al área, largos), por equipo y por puesto
    try:
        from . import passes as _passes
        ev_roles = pd.read_csv(out / "events.csv") if (out / "events.csv").exists() else events
        pg = _passes.geometry(ev_roles, possession, ball, tracks, fps, pitch)
        passing = _passes.summarise(pg)
    except Exception as e:  # noqa: BLE001
        passing = {"error": str(e)[:200]}
    (out / "passes.json").write_text(json.dumps(passing, ensure_ascii=False, default=float))
    for t in ("A", "B"):
        if isinstance(ts.get(t), dict) and isinstance(passing.get(t), dict):
            ts[t]["passing"] = {k: v for k, v in passing[t].items() if k != "by_role"}
    (out / "team_style.json").write_text(json.dumps(ts, ensure_ascii=False, default=float))
    return dict(team_style=ts, roles={t: {k: v.get(k) for k in ("formation", "formation_in_possession",
                                                                 "formation_out_of_possession", "defensive_line_m",
                                                                 "block_length_m", "block_width_m")}
                                      for t, v in rl.items() if isinstance(v, dict) and v.get("available")})
