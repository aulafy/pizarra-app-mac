"""Exporta output/<clip>/ a web/data/<clip>.json para la interfaz.

Uso: .venv/bin/python export_web.py 0bfacc_0
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from analytics import biblioteca, posesion
from analytics.metrics import HI_KMH, SPRINT_KMH, SPRINT_MIN_S

ROOT = Path(__file__).parent


def r2(a):
    return [None if (v is None or (isinstance(v, float) and np.isnan(v))) else round(float(v), 2) for v in a]


def est_ranges(tr: pd.DataFrame) -> list[list[int]]:
    """Tramos [k0, k1] (índices desde f0) con posición estimada, no medida."""
    if "estimated" not in tr:
        return []
    e = tr["estimated"].fillna(False).astype(bool).to_numpy()
    out, k0 = [], None
    for k, v in enumerate(np.append(e, False)):
        if v and k0 is None:
            k0 = k
        elif not v and k0 is not None:
            out.append([k0, k - 1]); k0 = None
    return out


def ghost_on_pitch(ghost: pd.DataFrame, homs_path: Path, pitch, margin: float = 2.0) -> pd.DataFrame:
    """Detecciones sin track con posición: fuera las que están fuera del campo (público, banquillo) según la
    calibración definitiva. Sin ella en ese fotograma, vale lo que se vio del mismo track donde sí la hay."""
    if not len(ghost):
        return ghost
    if not homs_path.exists():                               # sin calibración definitiva: la marca del análisis
        return ghost[ghost["on_pitch_auto"].fillna(True).astype(bool)] if "on_pitch_auto" in ghost else ghost
    z = np.load(homs_path)
    Hs = {int(f): h for f, h in zip(z["frames"], z["H"])}
    g = ghost.copy()
    inside = pd.Series(np.nan, index=g.index)
    for f, rows in g[g["frame"].isin(Hs)].groupby("frame"):
        pts = rows[["foot_x_px", "foot_y_px"]].to_numpy(float)
        q = np.c_[pts, np.ones(len(pts))] @ np.asarray(Hs[int(f)], float).T
        xy = q[:, :2] / q[:, 2:3]
        ok = ((xy[:, 0] > -margin) & (xy[:, 0] < pitch.length + margin) &
              (xy[:, 1] > -margin) & (xy[:, 1] < pitch.width + margin) & (q[:, 2] > 0))
        inside.loc[rows.index] = ok.astype(float)
    g["_in"] = inside
    gr = g.groupby("track_id")
    track_in, evidence = gr["_in"].mean(), gr["_in"].count()  # NaN/0: nunca se vio con calibración fiable
    # portero y árbitro (asistentes en la banda incluidos) están en el campo; con pocas pruebas (< 15 fotogramas con
    # calibración fiable) no se decide nada (un portero salía «fuera» por 7 fotogramas en el borde de la imagen)
    staff = gr["cls"].agg(lambda c: c.value_counts().idxmax()).isin([1, 3])
    keep_track = staff | (evidence < 15) | (track_in >= 0.5)
    trusted = g["track_id"].map(~staff & (evidence >= 15))    # solo entonces manda cada fotograma
    row_in = g["_in"].where(trusted & g["_in"].notna(), g["track_id"].map(keep_track).astype(float))
    return g[row_in >= 0.5].drop(columns="_in")


def main(clip: str, video: str | None = None, white_team=None) -> None:
    src = ROOT / "output" / clip
    meta = json.loads((src / "meta.json").read_text())
    from analytics.profile import from_meta
    pitch = from_meta(meta)
    meta["profile"] = pitch.to_dict()                    # la web dibuja el campo con estas medidas
    from analytics.profile import landmarks as _lm
    meta["landmarks"] = _lm(pitch)                       # la calibración manual marca puntos de ESTE campo
    summary = json.loads((src / "summary.json").read_text())
    fps, n = meta["fps"], meta["frames"]
    tracks = pd.read_csv(src / "tracks.csv")
    players = pd.read_csv(src / "players.csv")
    dets = pd.read_csv(src / "detections.csv")
    ball = pd.read_csv(src / "ball.csv")
    pos = pd.read_csv(src / "possession.csv")
    events = pd.read_csv(src / "events.csv")
    shape = pd.read_csv(src / "team_shape.csv")

    out_tracks, idx = [], {}
    for _, p in players.iterrows():
        tr = tracks[tracks["track_id"] == p["track_id"]].sort_values("frame")
        if tr.empty:
            continue
        f0, f1 = int(tr["frame"].min()), int(tr["frame"].max())
        tr = tr.drop_duplicates("frame").set_index("frame").reindex(range(f0, f1 + 1))   # (tracks unidos: frames repetidos)
        v = tr["speed_kmh"]
        v1 = v.rolling(int(fps), center=True, min_periods=int(fps)).mean()
        step = np.hypot(tr["x"].diff(), tr["y"].diff()).where(v.notna(), 0).fillna(0)
        cd = step.cumsum()
        chi = step.where(v >= pitch.high_kmh, 0).cumsum()
        sprint_ends, run = [], 0
        for i, s in enumerate((v >= pitch.sprint_kmh).to_numpy()):
            if s:
                run += 1
            else:
                if run >= SPRINT_MIN_S * fps:
                    sprint_ends.append(f0 + i)
                run = 0
        idx[p["label"]] = len(out_tracks)
        out_tracks.append(dict(
            label=p["label"], team=p["team"] if isinstance(p["team"], str) else None,
            role=p["role"], track_id=int(p["track_id"]), f0=f0,
            x=r2(tr["x"]), y=r2(tr["y"]), v=r2(v), v1=r2(v1), cd=r2(cd), hi=r2(chi),
            sprints=sprint_ends, est=est_ranges(tr)))

    tid_to_idx = {t["track_id"]: i for i, t in enumerate(out_tracks)}
    boxes = [[] for _ in range(n)]
    for row in dets[dets["track_id"].isin(tid_to_idx)].itertuples():
        boxes[row.frame].append([tid_to_idx[row.track_id], round(row.x1), round(row.y1),
                                 round(row.x2), round(row.y2)])
    # Personas detectadas cuyo track no llega al campo (calibración fallida en esos fotogramas, track muy corto): en
    # el vídeo también llevan su círculo, aunque no tengan posición ni métricas. Índice negativo propio de cada track
    # y un código: equipo "A"/"B" (voto de la camiseta), "R" árbitro, "G" portero (su equipo se decide por posición).
    # Fuera: público y banquillo (fuera del campo con calibración válida).
    ghost = dets[~dets["track_id"].isin(tid_to_idx) & dets["cls"].isin([1, 2, 3])]
    # dentro o fuera del campo, solo con la calibración definitiva (homs_final: fotogramas que pasan los controles):
    # con la automática cruda un portero salía a 35 m del campo y se quedaba sin círculo. En un fotograma sin
    # calibración fiable, cada track hereda lo que se vio de él donde sí la hay (si no se vio nunca, se deja)
    ghost = ghost_on_pitch(ghost, src / "homs_final.npz", pitch)
    if len(ghost):
        g = ghost.groupby("track_id")
        cls_of = g["cls"].agg(lambda c: c.value_counts().idxmax())
        vote = g["team_vote"].agg(lambda v: v.dropna().mode().iloc[0] if v.notna().any() else np.nan) \
            if "team_vote" in ghost else pd.Series(np.nan, index=cls_of.index)
        code = {}
        for tid in cls_of.index:
            c = cls_of[tid]
            if c == 3:
                code[tid] = "R"
            elif c == 1:
                code[tid] = "G"
            else:
                v = vote.get(tid)
                code[tid] = None if pd.isna(v) else ("B" if int(v) == 1 else "A")   # como metrics: 0 → A, 1 → B
        for row in ghost.itertuples():
            boxes[row.frame].append([-(int(row.track_id) + 1), round(row.x1), round(row.y1), round(row.x2), round(row.y2),
                                     code.get(row.track_id)])

    ball_f = [None] * n
    for row in ball.itertuples():
        if not np.isnan(row.x_px):
            ball_f[row.frame] = [round(row.x_px), round(row.y_px),
                                 None if np.isnan(row.x) else round(row.x, 2),
                                 None if np.isnan(row.y) else round(row.y, 2), bool(row.detected)]

    poss = [-1] * n
    for row in pos.itertuples():
        if isinstance(row.possessor, str) and row.possessor in idx:
            poss[row.frame] = idx[row.possessor]

    shape_f = [{} for _ in range(n)]
    for row in shape.itertuples():
        shape_f[row.frame][row.team_label] = [round(row.width_m, 1), round(row.depth_m, 1)]

    ev = [dict(frame=int(e.frame), t=float(e.time_s), type=e.type,
               release_s=float(e.release_s) if pd.notna(getattr(e, "release_s", None)) else None,
               src=idx.get(e.from_label), dst=idx.get(e.to_label), team=e.team,
               **({"fr": e.from_role, "tr": e.to_role} if "from_role" in events.columns and isinstance(e.from_role, str)
                  and isinstance(e.to_role, str) else {}))
          for e in events.itertuples()]

    # Homografía imagen->campo cada `step` frames, para dibujar las líneas del campo en la web
    homs_web = None
    hp = src / "homs_final.npz"
    if hp.exists():
        z = np.load(hp)
        step = 3
        byf = {int(f): H for f, H in zip(z["frames"], z["H"])}
        homs_web = dict(step=step, H=[[round(float(v), 8) for v in (byf[f] / byf[f][2, 2]).flatten()] if f in byf else None
                                      for f in range(0, n, step)])
    mom_path = src / "moments.json"
    tactics = json.loads(mom_path.read_text()) if mom_path.exists() else {"thresholds": {}, "moments": []}
    sh_path = src / "shots.json"
    shots = json.loads(sh_path.read_text()) if sh_path.exists() else {"shots": [], "summary": {}, "kickoffs": []}
    ts_path = src / "team_style.json"
    team_style = json.loads(ts_path.read_text()) if ts_path.exists() else {}
    rl_path = src / "roles.json"
    roles = json.loads(rl_path.read_text()) if rl_path.exists() else {}
    pa_path = src / "passes.json"
    passing = json.loads(pa_path.read_text()) if pa_path.exists() else {}
    ph_path = src / "phases.json"
    phases = json.loads(ph_path.read_text()) if ph_path.exists() else {"phases": [], "summary": {}, "thresholds": {}}
    # alineaciones oficiales (analytics/official.py, tools/import_lineups.py): nombre encima de cada jugador según su
    # puesto y el minuto (los cambios relevan al que sale), goles oficiales con el momento del vídeo
    official = None
    of_path = src / "official.json"
    rf_path = src / "roles_frames.csv"
    if of_path.exists() and rf_path.exists() and roles:
        from analytics import official as OF
        off = json.loads(of_path.read_text())
        rf = pd.read_csv(rf_path)
        tmeta = [dict(track_id=t["track_id"], team=t["team"], role=t["role"], mid_frame=t["f0"] + len(t["x"]) // 2)
                 for t in out_tracks]
        to_clock, to_frame = OF.clock_mapper(meta, fps, roles.get("halftime_frame"), shots.get("kickoffs", []))
        nm = OF.names_for_tracks(off, roles, rf, tmeta, to_clock)
        for t in out_tracks:
            hit = nm["tracks"].get(t["track_id"])
            if hit:
                t["pname"] = hit["name"]
        # dorsales leídos (tools/read_numbers.py): el nombre del dorsal manda sobre el del puesto
        by_num, ghost_names = {}, {}
        if (src / "numbers.json").exists():
            by_num = OF.number_segments(json.loads((src / "numbers.json").read_text()), off, to_clock)
        n_num = 0
        for t in out_tracks:
            segs = by_num.get(int(t["track_id"]))
            if segs:
                names_ = [s_[2] for s_ in segs]
                t["pname"] = max(set(names_), key=names_.count); t["pname_src"] = "dorsal"
                t["num_segs"] = [[s_[0] - t["f0"], s_[1] - t["f0"], s_[2]] for s_ in segs]
                n_num += 1
        for tid, segs in by_num.items():                       # recuadros sin campo (índice negativo en boxes)
            if not any(int(t["track_id"]) == tid for t in out_tracks):
                ghost_names[str(-(tid + 1))] = [[s_[0], s_[1], s_[2]] for s_ in segs]
        # tracks sin puesto: continuación de uno con nombre (se perdió un momento) o hueco libre en la forma del equipo
        n_link = OF.link_fragments(out_tracks, fps)
        n_slot = OF.fill_by_slots(out_tracks, roles, nm["role_of"], nm["holder_name"])
        n_link += OF.link_fragments(out_tracks, fps)
        # un nombre, un jugador a la vez (tramos de nombre por track según el puesto de cada momento)
        tid_team = {t["track_id"]: t["team"] for t in out_tracks}
        local_roles: dict = {}
        for r_ in rf.itertuples():
            if tid_team.get(r_.track_id) == r_.team:
                local_roles.setdefault(r_.track_id, []).append((int(r_.frame), r_.role))
        # visible = con recuadro en el vídeo (también donde la calibración no vale y no hay posición)
        box_vis: dict = {}
        for f_, bl in enumerate(boxes):
            for bx in bl:
                if bx[0] >= 0:
                    box_vis.setdefault(bx[0], set()).add(f_)
        vis_fn = lambda i, f_: f_ in box_vis.get(i, ())  # noqa: E731
        n_conf = OF.resolve_conflicts(out_tracks, local_roles, nm["role_of"], nm["holder_name"], fps, visible=vis_fn)
        n_conf += OF.dedupe_segments(out_tracks, visible=vis_fn)
        for k, names in nm["lineup_names"].items():
            if not roles[k].get("lineup_names"):              # el grafismo de la retransmisión manda si lo hubo
                roles[k]["lineup_names"] = names
                roles[k]["lineup_team"] = off["teams"][off["side"][k]]["name"]
                roles[k]["lineup_source"] = off.get("source")
                if nm["gk"].get(k):
                    roles[k]["lineup_gk"] = nm["gk"][k]
        gl = OF.goals(off)
        for g in gl:
            g["frame"] = (to_clock.period_frame(g["period"], g["t_s"]) if g.get("t_s") is not None else
                          to_frame(g["period"], g["clock_s"]) if g["clock_s"] is not None else None)
        # goles oficiales sobre los tiros detectados: el último tiro a puerta de ese equipo en el minuto y medio antes
        # del gol pasa a gol (con el goleador); si no se detectó ninguno, un gol aproximado en ese momento
        if not (meta.get("scoreboard") or {}).get("score"):
            sl = shots.setdefault("shots", [])
            for g in gl:
                if g["frame"] is None or g["team"] not in ("A", "B"):
                    continue
                cand = [x for x in sl if x["team"] == g["team"] and x.get("outcome") in ("a_puerta", "gol")
                        and g["frame"] - 90 * fps <= x["frame"] <= g["frame"] + 10 * fps and not x.get("official")]
                if cand:
                    x = max(cand, key=lambda x: x["frame"])
                    x.update(outcome="gol", official=True, scorer=g["scorer"])
                else:
                    sl.append(dict(team=g["team"], frame=int(g["frame"]), t=round(g["frame"] / fps, 2), end=int(g["frame"]),
                                   outcome="gol", approx=True, official=True, scorer=g["scorer"]))
            sl.sort(key=lambda x: x["frame"])
            shots["summary"] = {k: dict(shots=sum(x["team"] == k and not x.get("approx") for x in sl),
                                        on_target=sum(x["team"] == k and not x.get("approx") and x["outcome"] in ("a_puerta", "gol") for x in sl),
                                        goals=sum(x["team"] == k and x["outcome"] == "gol" for x in sl)) for k in ("A", "B")}
        if not (meta.get("scoreboard") or {}).get("clock") and to_clock.ko2 is not None:
            meta["match_clock"] = dict(ko2_s=round(to_clock.ko2 / fps, 2), source=off.get("source"))
        official = dict(source=off.get("source"), event=off.get("event"), league=off.get("league"),
                        formations={k: off["teams"][i].get("formation") for k, i in off["side"].items()},
                        goals=gl, named_tracks=len(nm["tracks"]), linked=n_link, by_shape=n_slot, conflicts=n_conf,
                        by_number=n_num, ghost_names=ghost_names)
        for t in out_tracks:
            t.pop("num_segs", None)
    # fútbol amateur (sin alineación oficial): nombres por dorsal leído (tools/read_numbers.py) y plantilla del club
    if official is None and (src / "numbers.json").exists():
        from analytics import official as OF
        mrec = next((x for x in json.loads((ROOT / "web" / "data" / "matches.json").read_text()) if x["id"] == clip), {}) \
            if (ROOT / "web" / "data" / "matches.json").exists() else {}
        by_num = OF.amateur_number_names(json.loads((src / "numbers.json").read_text()), mrec.get("roster"))
        ghost_names, n_num = {}, 0
        for t in out_tracks:
            segs = by_num.get(int(t["track_id"]))
            if segs and t.get("team") in ("A", "B"):
                names_ = [s_[2] for s_ in segs if s_[3] == t["team"]] or [s_[2] for s_ in segs]
                t["pname"] = max(set(names_), key=names_.count); t["pname_src"] = "dorsal"
                t["num_segs"] = [[s_[0] - t["f0"], s_[1] - t["f0"], s_[2]] for s_ in segs]
                n_num += 1
        for tid, segs in by_num.items():
            if not any(int(t["track_id"]) == tid for t in out_tracks):
                ghost_names[str(-(tid + 1))] = [[s_[0], s_[1], s_[2]] for s_ in segs]
        box_vis: dict = {}
        for f_, bl in enumerate(boxes):
            for bx in bl:
                if bx[0] >= 0:
                    box_vis.setdefault(bx[0], set()).add(f_)
        vis_fn = lambda i, f_: f_ in box_vis.get(i, ())  # noqa: E731
        # sin alineación que lo confirme: el nombre solo cerca de donde se leyó el dorsal (y no se pasa a otros
        # tramos: la unión de tramos ya la hizo stitch.py); luego, un nombre por jugador a la vez
        n_link = 0
        n_lim = OF.limit_amateur_names(out_tracks, fps)
        n_conf = OF.dedupe_segments(out_tracks, visible=vis_fn)
        OF.drop_short_segments(out_tracks, fps)
        for t in out_tracks:
            t.pop("num_segs", None)
            if t.get("pseg") is not None and not any(sg[2] for sg in t["pseg"]):
                t.pop("pseg"); t.pop("pname", None); t.pop("pname_src", None)
        official = dict(source="dorsales", by_number=n_num, linked=n_link, conflicts=n_conf, limited=n_lim,
                        ghost_names=ghost_names, goals=[], formations={})
    remap_manual_names(clip, boxes, out_tracks)             # nombres puestos a mano: al jugador de su recuadro
    remap_track_roles(clip, boxes, out_tracks)              # correcciones de equipo y rol, igual
    remap_revisiones(clip, boxes, out_tracks, tactics["moments"], fps)
    from analytics.live_reid import visual_links
    source = Path(video) if video else ROOT / "sports" / "examples" / "soccer" / "data" / f"{clip}.mp4"
    if white_team and source.is_file():
        from analytics.kit_review import inspect_kits, kit_segments
        meta["visual_kits"] = {white_team:"#eff6ff", ("B" if white_team=="A" else "A"):"#ffdc45"}
        samples = {f:{i:coords[:4] for i,*coords in row if i>=0} for f,row in enumerate(boxes) if row}
        segments = kit_segments(inspect_kits(source, samples, 0, n-1, fps), white_team)
        for i,t in enumerate(out_tracks):
            if t["role"]=="player":
                t["kitSegments"] = segments[i]
    links, _ = visual_links(dets, tracks, fps, source, ROOT / "models/reid_st2.pt")
    for link in links:
        if link["dst"] in tid_to_idx and link["src"] in tid_to_idx:
            target = out_tracks[tid_to_idx[link["dst"]]]
            target["visualLink"] = dict(parent=tid_to_idx[link["src"]],
                                        start=link["frame"], end=link["end"])
    from analytics.webdata import pack_track                # formato compacto (analytics/webdata.py)
    for t in out_tracks:
        pack_track(t)
    data = dict(clip=clip, meta=meta, summary=summary, tracks=out_tracks, boxes=boxes,
                ball=ball_f, possession=poss, events=ev, shape=shape_f,
                thresholds=summary["thresholds"], moments=tactics["moments"],
                tactic_thresholds=tactics["thresholds"], homs=homs_web,
                phases=phases.get("phases", []), phase_summary=phases.get("summary", {}),
                phase_thresholds=phases.get("thresholds", {}),
                shots=shots.get("shots", []), shot_summary=shots.get("summary", {}), roles=roles, team_style=team_style,
                passing=passing, official=official,
                calibration=meta.get("calibration"))
    web = ROOT / "web" / "data"
    web.mkdir(parents=True, exist_ok=True)
    tmp = web / f".{clip}.json.tmp"                        # de golpe: nunca queda un partido a medio escribir
    plano, dst_plano = src / "plano_campo.png", web / f"{clip}_plano.jpg"
    if (meta.get("calibration") or {}).get("track") == "panorama" and plano.exists():
        import cv2
        cv2.imwrite(str(dst_plano), cv2.imread(str(plano)), [cv2.IMWRITE_JPEG_QUALITY, 85])
    else:
        dst_plano.unlink(missing_ok=True)               # la calibración actual ya no es la del plano
    tmp.write_text(json.dumps(data, separators=(",", ":")))
    tmp.replace(web / f"{clip}.json")
    video_link = web / f"{clip}.mp4"
    src_video = source
    if not video_link.exists():
        os.symlink(src_video.resolve(), video_link)
    write_thumbnail(src_video, web / f"{clip}.jpg", n)
    upsert_match(clip, meta, summary)
    print(f"web/data/{clip}.json: {(web / f'{clip}.json').stat().st_size / 1e6:.2f} MB, {len(out_tracks)} tracks")


def write_thumbnail(video: Path, dst: Path, n_frames: int) -> None:
    import cv2
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(n_frames * 0.3))
    ok, frame = cap.read()
    cap.release()
    if ok:
        h, w = frame.shape[:2]
        cv2.imwrite(str(dst), cv2.resize(frame, (640, int(640 * h / w))), [cv2.IMWRITE_JPEG_QUALITY, 82])


DEMO_CLIPS = ["0bfacc_0", "2e57b9_0", "08fd33_0", "573e61_0", "121364_0"]


def remap_manual_names(clip: str, boxes: list, tracks: list) -> None:
    """Tras un nuevo análisis las etiquetas de jugador cambian: cada nombre puesto a mano vuelve al jugador que está en
    su recuadro de referencia (analytics/manual_names.py)."""
    with biblioteca.editar() as matches:
        m = next((x for x in matches if x["id"] == clip), None)
        if not m or not m.get("players_ref"):
            return
        from analytics.manual_names import remap
        players, refs, lost, changes = remap(m.get("players") or {}, m["players_ref"], boxes, tracks)
        m["players"], m["players_ref"] = players, refs
        if lost:
            m["players_lost"] = {**(m.get("players_lost") or {}), **lost}
    for old, new, name in changes:
        print(f"nombre «{name}»: {old} → {new or 'apartado (nadie en su recuadro)'}")


def remap_track_roles(clip: str, boxes: list, tracks: list) -> None:
    """Igual para las correcciones de «Revisar equipos» (track_roles / track_roles_ref)."""
    with biblioteca.editar() as matches:
        m = next((x for x in matches if x["id"] == clip), None)
        if not m or not m.get("track_roles_ref"):
            return
        from analytics.manual_names import remap
        roles, refs, lost, changes = remap(m.get("track_roles") or {}, m["track_roles_ref"], boxes, tracks)
        m["track_roles"], m["track_roles_ref"] = roles, refs
    if not changes:
        return
    print(f"correcciones de equipo: {len(changes)} reasignadas, {len(lost)} sin jugador en su recuadro")


def remap_revisiones(clip: str, boxes: list, tracks: list, moments: list, fps: float) -> None:
    """«No es el mismo jugador» y los momentos validados o descartados también siguen a su jugador y a su jugada."""
    from analytics.manual_names import remap_momentos, remap_parejas
    with biblioteca.editar() as matches:
        m = next((x for x in matches if x["id"] == clip), None)
        if not m:
            return
        if m.get("fix_no_ref"):
            m["fix_no"], m["fix_no_ref"] = remap_parejas(m.get("fix_no") or [], m["fix_no_ref"], boxes, tracks)
        if m.get("feedback"):
            m["feedback"] = remap_momentos(m["feedback"], moments, fps)


def upsert_match(clip: str, meta: dict, summary: dict) -> None:
    """Crea o actualiza la ficha del partido en web/data/matches.json (sin pisar lo que editó el usuario)."""
    with biblioteca.editar() as matches:
        _upsert(matches, clip, meta, summary)


def _upsert(matches: list, clip: str, meta: dict, summary: dict) -> None:
    m = next((x for x in matches if x["id"] == clip), None)
    if m is None:
        demo = clip in DEMO_CLIPS
        m = dict(id=clip, demo=demo,
                 title=f"Clip de demostración {DEMO_CLIPS.index(clip) + 1}" if demo else clip,
                 competition="Demostración (Bundesliga, DFL)" if demo else "",
                 matchday=None, date=None, venue="",
                 teams={"A": {"name": "Equipación clara", "color": "#3b82f6"},
                        "B": {"name": "Equipación oscura", "color": "#ef4444"}},
                 our="A", players={}, created=None)
        matches.append(m)
    # Colores de las equipaciones detectados en el vídeo, salvo que el usuario haya elegido otros
    defaults = {"#3b82f6", "#ef4444"}
    kc = meta.get("kit_colors") or {}
    for k in ("A", "B"):
        t = m.setdefault("teams", {}).setdefault(k, {})
        col = kc.get(k) or {"A": "#3b82f6", "B": "#ef4444"}[k]   # sin color fiable (dos equipos iguales): por defecto
        if t.get("auto_color") or t.get("color", "").lower() in defaults or not t.get("color"):
            t["color"] = col
            t["auto_color"] = True          # si el usuario lo cambia a mano, la ficha guarda su color
    # Nombres de los equipos leídos en el marcador de la retransmisión (ARS, CHE...), salvo que el usuario los cambiara
    sb = meta.get("scoreboard") or {}
    if sb.get("abbr") and sb.get("left_is") and (sb.get("side_confidence") or 0) >= 0.15:
        sides = {sb["left_is"]: sb["abbr"][0], ("B" if sb["left_is"] == "A" else "A"): sb["abbr"][1]}
        default_names = {"Equipación clara", "Equipación oscura", ""}
        for k, ab in sides.items():
            t = m.setdefault("teams", {}).setdefault(k, {})
            if t.get("auto_name") or t.get("name", "") in default_names:
                t["name"] = ab; t["short"] = ab[:3]; t["auto_name"] = True
    if m.get("status") not in ("processing", "queued"):     # en la cola manda serve.py: aún le quedan pasos por cerrar
        m.update(status="ready", progress=1.0)
    m.update(seconds=meta["seconds"],
             **posesion.de_archivo(ROOT / "web" / "data" / f"{clip}.json", m),   # la misma cuenta que hacen las páginas
             calib_quality=(meta.get("calibration_check") or {}).get("label"))
    m.pop("error", None)


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("clip", nargs="?", default="0bfacc_0")
    p.add_argument("--video", help="ruta del vídeo (por defecto, los clips de demostración)")
    p.add_argument("--white-vs-yellow", choices=["A","B"], help="Equipo blanco en partido diurno contra amarillo con pantalón azul")
    a = p.parse_args()
    main(a.clip, a.video, a.white_vs_yellow)
