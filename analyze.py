"""Analiza un vídeo de fútbol y exporta métricas.

Uso:
  .venv/bin/python analyze.py sports/examples/soccer/data/0bfacc_0.mp4 --render
Salida en output/<nombre>/:
  detections.csv  crudo por frame (cajas, ID, rol, metros)
  tracks.csv      trayectorias suavizadas con velocidad
  players.csv     resumen físico por jugador
  events.csv      pases y pérdidas estimados
  team_shape.csv  anchura/profundidad por frame
  possession.csv  poseedor por frame
  summary.json    totales por equipo + metadatos
  annotated.mp4   (con --render)
"""
import argparse
import json
import shutil
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import logging  # noqa: E402

from ultralytics.utils import LOGGER  # noqa: E402

LOGGER.setLevel(logging.ERROR)

import sports.common.team as _team  # noqa: E402

_team.tqdm = lambda it, **_: it  # silenciar la barra por cada predict

from analytics.metrics import compute  # noqa: E402
from analytics.pipeline import Settings, extract  # noqa: E402


def step(text: str) -> None:
    """Paso del análisis, legible por el servidor (serve.py lo enseña en la ficha mientras se procesa)."""
    print(f"PASO: {text}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("video", type=Path)
    p.add_argument("--device", default="mps")
    p.add_argument("--max-frames", type=int)
    p.add_argument("--render", action="store_true")
    p.add_argument("--reuse", action="store_true", help="reutilizar detections.csv si existe")
    p.add_argument("--equipos", action="store_true", help="con --reuse: volver a decidir el equipo de cada jugador si no se hizo ya así")
    p.add_argument("--no-stitch", action="store_true", help="no unir los tramos de cada jugador (stitch.py)")
    p.add_argument("--no-auto-anchor", action="store_true", help="no probar las anclas automáticas de calibración")
    p.add_argument("--backend", default="auto", choices=["auto", "coreml", "torch"])
    p.add_argument("--pitch-every", type=int, default=2)
    p.add_argument("--frame-stride", type=int, default=2)
    p.add_argument("--comprobar-encuadre", action="store_true", help="parar (código 4) si el plano es demasiado cercano")
    p.add_argument("--avance", type=Path, help="carpeta donde guardar por dónde va la detección, para seguir si se corta")
    p.add_argument("--out-name", help="carpeta de salida (por defecto, el nombre del vídeo)")
    a = p.parse_args()

    out = Path("output") / (a.out_name or a.video.stem)
    out.mkdir(parents=True, exist_ok=True)
    # perfil del partido (medidas, formato, categoría) desde su ficha; sin perfil, fútbol 11 de 105 x 68
    from analytics import partes
    from analytics.profile import from_profile
    try:
        _ms = json.loads(Path("web/data/matches.json").read_text())
        _m = next((m for m in (_ms if isinstance(_ms, list) else _ms.get("matches", [])) if m.get("id") == out.name), {})
    except (OSError, json.JSONDecodeError):
        _m = {}
    pitch = from_profile(_m.get("profile"))

    import pandas as pd
    if a.reuse and (out / "homographies.csv").exists():
        dets = pd.read_csv(out / "detections.csv")
        ball = pd.read_csv(out / "ball_raw.csv")
        homs = pd.read_csv(out / "homographies.csv")
        meta = json.loads((out / "meta.json").read_text())
        if _m.get("profile") or meta.get("profile"):  # al recalcular, manda el perfil actual de la ficha
            medido = (meta.get("calibration") or {}).get("pitch")
            if medido:                                   # medidas sacadas del vídeo al calibrar (analytics/plano.py)
                from dataclasses import replace
                pitch = replace(pitch, length=float(medido["length"]), width=float(medido["width"]))
            meta["profile"] = pitch.to_dict(); meta["pitch_m"] = [pitch.length, pitch.width]
        # color de equipación con el cálculo actual (sin volver a detectar)
        from analytics.pipeline import KIT_COLORS_V, kit_colors_from_video
        if meta.get("kit_colors_v") != KIT_COLORS_V and (out / "tracks.csv").exists():
            _tr = pd.read_csv(out / "tracks.csv", usecols=["track_id", "team_label"]).drop_duplicates("track_id")
            _kc = kit_colors_from_video(a.video, dets, dict(zip(_tr["track_id"], _tr["team_label"])))
            if len(_kc) in (0, 2):                       # vacío = los dos iguales: colores por defecto
                meta["kit_colors"] = _kc; meta["kit_colors_v"] = KIT_COLORS_V
                print(f"colores de equipación: {_kc or 'iguales en los dos equipos, por defecto'}", flush=True)
    else:
        # la calibración de un análisis anterior depende solo del vídeo (y de las medidas del campo): se guarda para
        # quedarse con ella si encaja mejor que la nueva (p. ej. la mejorada con anclas automáticas o a mano)
        _prev_ok = False
        if (out / "homographies.csv").exists() and (out / "meta.json").exists() and not a.max_frames:
            try:
                _om = json.loads((out / "meta.json").read_text())
                _op = _om.get("profile") or {}
                _cal = _om.get("calibration") or {}
                if _cal.get("pitch") and _cal.get("pitch_from"):     # el campo se midió al calibrar: cuenta la ficha de la que partió
                    _op = dict(_op, length=_cal["pitch_from"][0], width=_cal["pitch_from"][1])
                _prev_ok = (abs(float(_op.get("length", 0)) - pitch.length) < 0.01 and
                            abs(float(_op.get("width", 0)) - pitch.width) < 0.01 and
                            _op.get("layout", "own") == getattr(pitch, "layout", "own") and
                            (_om.get("calibration_check") or {}).get("score") is not None)
            except (OSError, ValueError, json.JSONDecodeError):
                _prev_ok = False
            if _prev_ok:
                shutil.copy(out / "homographies.csv", out / "homographies_prev.csv")
                (out / "calibration_prev.json").write_text(json.dumps(_cal))     # su lente y sus medidas: sin ellas no vale
        if not _prev_ok:
            (out / "homographies_prev.csv").unlink(missing_ok=True)
        from analytics.encuadre import EncuadreCercano
        try:
            dets, ball, homs, meta = extract(a.video, Settings(device=a.device, max_frames=a.max_frames,
                                                                    comprobar_encuadre=a.comprobar_encuadre,
                                                                    backend=a.backend, pitch_every=a.pitch_every,
                                                                    frame_stride=a.frame_stride, pitch=pitch, live=out.name,
                                                                    cortes=tuple(partes.cortes(_m))), avance=a.avance)
        except EncuadreCercano as e:
            print(f"FRAMING_CLOSE: {e}", flush=True)
            sys.exit(4)
        dets.to_csv(out / "detections.csv", index=False)
        ball.to_csv(out / "ball_raw.csv", index=False)
        homs.to_csv(out / "homographies.csv", index=False)
        for stale in ("homographies_preanchor.csv", "auto_anchors.json", "auto_anchors_all.json", "ball_raw_prefill.csv",
                      "homographies_preptz.csv", "homographies_precrop.csv", "camera_flow.npz", "detections_raw.csv",
                      "track_lab_raw.json"):
            (out / stale).unlink(missing_ok=True)          # de un análisis anterior: no valen para este
        if (out / "numbers.json").exists():               # dorsales leídos por id de track: ya no valen
            (out / "numbers.json").replace(out / "numbers_stale.json")
        _cf = meta.pop("_camera_flow", None)             # movimiento de cámara medido durante el seguimiento
        if _cf is not None and not meta.get("fixed_camera"):
            from analytics.stabilize import save as _save_cf
            _save_cf(_cf, out / "camera_flow.npz")
        # el balón es el candidato de más confianza de los que se mueven (analytics/balon_quieto.py)
        _cand = meta.pop("_ball_candidates", None)
        (out / "ball_candidates.csv").unlink(missing_ok=True)
        if _cand is not None and len(_cand):
            from analytics.balon_quieto import elige, fondo
            _cand.to_csv(out / "ball_candidates.csv", index=False)
            _fl = fondo(dict(meta, camera_flow=str(out / "camera_flow.npz") if (out / "camera_flow.npz").exists() else None))
            ball, _solo = elige(_cand, _fl, meta["fps"], float(max(meta["width"], meta["height"])),
                                meta.get("camera_cuts") or [], meta.get("frame_stride"))
            meta["ball_chosen"], meta["ball_only_still_frames"] = _fl is not None, _solo
            ball.to_csv(out / "ball_raw.csv", index=False)
            print(f"balón: {len(ball)} fotogramas; en otros {_solo} solo había algo quieto", flush=True)
        # balón poco visto (lejos, pequeño): buscarlo con zoom donde debería estar (tools/ball_fill.py)
        if len(ball) and ball["frame"].nunique() < 0.8 * -(-meta["frames"] // max(1, meta.get("frame_stride") or 1)):
            (out / "meta.json").write_text(json.dumps(meta, indent=2, default=float))
            import subprocess as _sp
            step("Buscando el balón con zoom")
            sys.stdout.flush()
            r = _sp.run([sys.executable, "tools/ball_fill.py", out.name, "--no-recompute", "--stride", "2"])
            if r.returncode == 0:
                ball = pd.read_csv(out / "ball_raw.csv")
        (out / "meta.json").write_text(json.dumps(meta, indent=2, default=float))

    if _m.get("parts"):
        meta["parts"] = _m["parts"]                       # varios vídeos: dónde se unen y dónde empieza la 2.ª parte
    meta["video_path"] = str(a.video)                   # para el filtro de calibración por fotograma
    # movimiento de cámara medido con el fondo: estabiliza la calibración (analytics/stabilize.py). Una vez por vídeo.
    flow_path = out / "camera_flow.npz"
    if not meta.get("fixed_camera") and not flow_path.exists() and len(homs):
        import time as _t
        from analytics.stabilize import flow_pass, save as _save_flow
        _t0 = _t.time()
        step("Siguiendo el movimiento de la cámara")
        _fl = flow_pass(a.video, dets, stride=int(meta.get("frame_stride", 2)),
                        progress=lambda x: print(f"movimiento de cámara: {int(100 * x)}%", flush=True))
        _save_flow(_fl, flow_path)
        print(f"movimiento de cámara: medidos {_fl['ok'].mean():.1%} de {len(_fl['frames'])} fotogramas · "
              f"{_t.time() - _t0:.0f} s", flush=True)
    if flow_path.exists() and not meta.get("fixed_camera"):
        meta["camera_flow"] = str(flow_path)
    # equipo de cada jugador, mirado muchas veces, y seguimientos que saltan de un jugador a un rival (analytics/equipos.py)
    if (a.equipos or not a.reuse) and len(dets) and not meta.get("team_split"):
        from analytics.dobles import quita_dobles, quita_no_personas
        from analytics.equipos import corrige, lleva_dorsales
        dets, meta["not_people"] = quita_no_personas(dets)   # focos, vallas, gente sentada, el balón
        dets, meta["double_boxes"] = quita_dobles(dets)      # la misma persona con dos recuadros a la vez
        if meta["double_boxes"] or meta["not_people"]:
            dets.to_csv(out / "detections.csv", index=False)
        step("Separando los equipos")
        try:
            _d = corrige(a.video, dets, meta)
            if _d is not dets:
                if a.reuse:                                  # partido ya analizado: los dorsales leídos siguen a su jugador
                    meta.pop("team_relabel", None)           # el aviso de dudosos era del reparto anterior
                    if (out / "numbers.json").exists():
                        _n = lleva_dorsales(json.loads((out / "numbers.json").read_text()), dets, _d)
                        (out / "numbers.json").write_text(json.dumps(_n))
                dets = _d; dets.to_csv(out / "detections.csv", index=False)
                (out / "meta.json").write_text(json.dumps(meta, indent=2, default=float))   # van juntos: colores y números de seguimiento
            print(f"equipos por recortes: {meta['team_split']}", flush=True)
        except Exception as e:  # noqa: BLE001                # con el reparto de antes el análisis sigue valiendo
            print(f"equipos por recortes: no se ha podido ({e})", flush=True)
            meta["team_split"] = dict(motivo=str(e)[:200])
    # fútbol amateur: un jugador sale partido en decenas de tramos (cruces, oclusiones, zoom). Se unen por posición
    # (llevada con el movimiento de cámara) y color de camiseta (stitch.py). En retransmisión, no (cortes de plano).
    _mins = max(1e-6, meta.get("frames", 0) / max(meta.get("fps", 25), 1) / 60)
    if (flow_path.exists() or (out / "camera.npz").exists()) and not meta.get("stitching") \
            and len(meta.get("camera_cuts") or []) / _mins <= 0.5 and not a.no_stitch:
        import subprocess as _sp
        step("Uniendo los tramos de cada jugador")
        (out / "meta.json").write_text(json.dumps(meta, indent=2, default=float))
        r = _sp.run([sys.executable, "stitch.py", out.name, "--video", str(a.video), "--no-recompute"],
                    capture_output=True, text=True)
        print(r.stdout.strip()[-300:], flush=True)
        if r.returncode == 0:
            dets = pd.read_csv(out / "detections.csv")
            _um = json.loads((out / "meta.json").read_text())
            meta["stitching"] = _um.get("stitching")
            if _um.get("track_lab"):                         # colores ya con los números de las cadenas (árbitros falsos)
                meta["track_lab"] = _um["track_lab"]
        else:
            print(f"unión de tramos fallida: {r.stderr.strip()[-300:]}", flush=True)
    from analytics.metrics import CalibrationNeeded
    from analytics.calib_check import check as calib_check, con_marcas
    from analytics.profile import from_meta as _fm

    def _nota(chk):
        """Con qué se comparan dos calibraciones: la ventaja sobre el azar (la nota de líneas sola premia el ruido)."""
        chk = chk or {}
        return chk.get("advantage") if chk.get("advantage") is not None else 0.0

    def _check(res_):
        try:
            from analytics.fixedcal import FixedCamera
            cam = FixedCamera.from_dict(meta["fixed_camera"]) if meta.get("fixed_camera") else None
            chk = calib_check(a.video, res_["H"], _fm(meta), camera=cam)
            # las líneas pueden encajar con una calibración equivocada; si los jugadores salen amontonados o fuera
            # del campo en buena parte del vídeo, la etiqueta no puede ser «buena» (issue #4)
            pl = meta.get("calibration_plausibility") or {}
            share = pl.get("implausible_share") or 0
            if pl.get("checked", 0) >= 10 and share > 0.15 and chk.get("label") == "buena":
                chk = dict(chk, label="mala" if share > 0.4 else "dudosa", label_lines="buena",
                           reason=f"jugadores inverosímiles en el {share:.0%} de los fotogramas comprobados")
            return con_marcas(chk, meta.get("calibration"), pl)
        except Exception as e:  # noqa: BLE001
            return dict(score=None, label="error", error=str(e)[:200])

    def _auto_anchor():
        """Cámara de grada que el modelo de puntos no entiende: anclas automáticas con el círculo central y
        propagación a los demás fotogramas (tools/auto_anchors.py + tools/anchor_calibrate.py)."""
        import subprocess as _sp
        step("Calibrando el campo automáticamente")
        (out / "meta.json").write_text(json.dumps(meta, indent=2, default=float))
        r = _sp.run([sys.executable, "tools/auto_anchors.py", out.name], capture_output=True, text=True)
        print(r.stdout.strip()[-300:], flush=True)
        anchors = json.loads((out / "auto_anchors.json").read_text()) if (out / "auto_anchors.json").exists() else {}
        if r.returncode or not anchors:
            return None
        r = _sp.run([sys.executable, "tools/anchor_calibrate.py", out.name, "--no-recompute"], capture_output=True, text=True)
        print(r.stdout.strip()[-400:], flush=True)
        return pd.read_csv(out / "homographies.csv") if r.returncode == 0 else None

    tried_anchor = a.no_auto_anchor
    step("Calculando posiciones y métricas")
    try:
        res = compute(dets, ball, homs, meta)
    except CalibrationNeeded as e:
        homs2 = None if tried_anchor else _auto_anchor()
        meta["auto_anchor_tried"] = True; tried_anchor = True
        try:
            if homs2 is None:
                raise e
            homs = homs2; res = compute(dets, ball, homs, meta)
        except CalibrationNeeded as e2:
            print(f"CALIBRATION_NEEDED: {e2}", flush=True)
            sys.exit(3)
    # control de calidad de la calibración (líneas proyectadas vs. líneas reales del césped)
    meta["calibration_check"] = _check(res)
    if not tried_anchor and meta["calibration_check"].get("label") in ("mala", "dudosa", "sin_lineas"):
        before = meta["calibration_check"]
        homs2 = _auto_anchor(); meta["auto_anchor_tried"] = True
        if homs2 is not None:
            try:
                res2 = compute(dets, ball, homs2, meta); chk2 = _check(res2)
            except CalibrationNeeded:
                res2, chk2 = None, None
            if chk2 and _nota(chk2) > _nota(before) + 0.05:
                res, homs = res2, homs2; meta["calibration_check"] = chk2
                meta["auto_anchor"] = dict(before=_nota(before), after=_nota(chk2))
                print(f"calibración mejorada con anclas automáticas: {_nota(before)} → {_nota(chk2)}", flush=True)
            else:                                        # no mejora: se deja la calibración de antes
                import shutil as _sh
                if (out / "homographies_preanchor.csv").exists():
                    _sh.copy(out / "homographies_preanchor.csv", out / "homographies.csv")
    # calibración del análisis anterior (mismo vídeo y medidas): si encaja mejor con las líneas, se queda esa
    if (out / "homographies_prev.csv").exists() and not a.reuse:
        _nueva, _ganada = meta, False
        try:
            _hp = pd.read_csv(out / "homographies_prev.csv")
            _cal = json.loads((out / "calibration_prev.json").read_text()) if (out / "calibration_prev.json").exists() else {}
            meta = dict(_nueva, calibration=_cal)
            if _cal.get("pitch"):
                meta["profile"] = dict(pitch.to_dict(), **{k: float(_cal["pitch"][k]) for k in ("length", "width")})
                meta["pitch_m"] = [meta["profile"]["length"], meta["profile"]["width"]]
            _rp = compute(dets, ball, _hp, meta); _cp = _check(_rp)
            _now = _nota(_nueva.get("calibration_check"))
            if _nota(_cp) > _now + 0.05:
                print(f"calibración anterior mejor: {_nota(_cp)} frente a {_now}: se mantiene", flush=True)
                res, homs = _rp, _hp
                _hp.to_csv(out / "homographies.csv", index=False)
                meta["calibration_check"] = _cp
                meta["calibration_kept_previous"] = dict(previous=_nota(_cp), new=_now)
                _ganada = True
        except CalibrationNeeded:
            pass
        if not _ganada:
            meta = _nueva
    from analytics.encuadre import encuadre
    meta["encuadre"] = encuadre(dets, meta["height"])
    # equipos desequilibrados (p. ej. el clasificador mezcló una equipación con el público): reclasificar por color
    tA = res["tracks"]; tA = tA[tA["role"] == "player"]["team_label"]
    shareA = float((tA == "A").mean()) if len(tA) else 0.5
    if not 0.35 <= shareA <= 0.65 and not meta.get("team_relabel") and "cortes" not in (meta.get("team_split") or {}):
        import subprocess as _sp
        for name in ["tracks"]:
            res[name].to_csv(out / f"{name}.csv", index=False)
        r = _sp.run([sys.executable, "tools/relabel_teams.py", out.name, "--apply"], capture_output=True, text=True)
        print(r.stdout.strip()[-300:], flush=True)
        if r.returncode == 0:
            meta = json.loads((out / "meta.json").read_text()) | {k: meta[k] for k in meta if k not in ("team_relabel",)}
            dets = pd.read_csv(out / "detections.csv")
            res = compute(dets, ball, homs, meta)
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=float))   # con lo que añade compute
    dets = res["dets"]
    for name in ["tracks", "players", "events", "team_shape", "possession", "ball"]:
        res[name].to_csv(out / f"{name}.csv", index=False)
    import numpy as np
    if res["H"]:
        fr = np.array(sorted(res["H"]))
        np.savez_compressed(out / "homs_final.npz", frames=fr, H=np.stack([res["H"][f] for f in fr]))
    from analytics.tactics import TH, detect
    from analytics.profile import from_meta
    step("Detectando momentos tácticos")
    pitch_used = from_meta(meta)
    moments = detect(res["tracks"], res["ball"], res["possession"], res["events"], meta["fps"], meta["frames"], pitch=pitch_used)
    import analytics.tactics as _tac
    (out / "moments.json").write_text(json.dumps({"thresholds": _tac.TH, "moments": moments},
                                                 indent=1, ensure_ascii=False, default=float))
    from analytics import phases as phases_mod
    ph = phases_mod.detect(res["tracks"], res["ball"], res["possession"], meta["fps"], meta["frames"], pitch=pitch_used)
    (out / "phases.json").write_text(json.dumps(ph, ensure_ascii=False, default=float))
    res["summary"]["phases"] = ph["summary"]
    # marcador de la retransmisión (equipos, reloj, resultado), una vez por vídeo
    sb_path = out / "scoreboard.json"
    if not sb_path.exists():
        step("Leyendo el marcador")
        from analytics import scoreboard as _sb
        import time as _t
        _t0 = _t.time()
        try:
            board = _sb.analyse(a.video, meta["fps"], meta.get("kit_colors"))
        except Exception as e:  # noqa: BLE001
            board = dict(available=False, reason=str(e)[:200])
        sb_path.write_text(json.dumps(board, ensure_ascii=False, default=float))
        print(f"marcador: {board.get('abbr') or board.get('reason')} · resultado {[s['score'] for s in board.get('score', [])]} · "
              f"{_t.time() - _t0:.0f} s", flush=True)
    board = json.loads(sb_path.read_text())
    # alineaciones del grafismo de la retransmisión (dorsal, nombre, sitio en el dibujo), una vez por vídeo
    lu_path = out / "lineups.json"
    if not lu_path.exists():
        step("Buscando las alineaciones")
        from analytics import lineups as _lu
        try:
            lu = _lu.find([Path(a.video), Path(a.video).with_suffix(".squeezed.mp4")], meta["fps"])
        except Exception as e:  # noqa: BLE001
            lu = dict(available=False, reason=str(e)[:200])
        lu_path.write_text(json.dumps(lu, ensure_ascii=False, default=float))
        print(f"alineaciones: {[(t['title'], len(t['players'])) for t in lu.get('teams', [])] or lu.get('reason', 'no hay')}",
              flush=True)
    if board.get("available"):
        meta["scoreboard"] = {k: board.get(k) for k in ("abbr", "left_is", "side_confidence", "board_colors", "clock",
                                                       "score", "goals")}
        (out / "meta.json").write_text(json.dumps(meta, indent=2, default=float))
    from analytics import shots as shots_mod
    sh = shots_mod.detect(res["tracks"], res["ball"], res["possession"], meta["fps"], meta["frames"], pitch=pitch_used)
    sh = shots_mod.apply_board(sh, board, meta["fps"])
    (out / "shots.json").write_text(json.dumps(sh, ensure_ascii=False, default=float))
    step("Puestos, dibujo y estilo de juego")
    from analytics.coach import enrich                      # puestos, dibujo, estilo y puestos en momentos/pases
    res["summary"].update(enrich(out, res["tracks"], res["ball"], res["possession"], res["events"], moments, _tac.TH,
                                 meta, pitch_used))
    res["summary"]["shots"] = sh["summary"]
    summary_txt = json.dumps(res["summary"], indent=2, ensure_ascii=False, default=float)
    (out / "summary.json").write_text(summary_txt)

    print(summary_txt)
    print(res["players"].to_string(index=False))
    print(res["events"].to_string(index=False))
    print(f"\nFases de juego: {len(ph['phases'])} · {ph['summary']}")
    print(f"Tiros: {len(sh['shots'])} · {sh['summary']}")
    print(f"\nMomentos tácticos: {len(moments)}")
    for m in moments:
        print(f"  {m['t']:6.1f}s {m['team']} {m['kind']:7s} {m['type']:20s} valor={m['value']} {m['players']}")

    if a.render:
        from analytics.render import render
        render(a.video, dets, res, out / "annotated.mp4")
    print(f"\nResultados en {out}/")
