"""Consultas sobre los partidos analizados: lo que usan la CLI (tools/pizarra.py), el servidor MCP
(tools/pizarra_mcp.py) y la skill de Claude Code. Solo lectura, salvo cortar un clip o generar el informe.

Cada respuesta es un dict serializable y lleva avisos («notas») cuando un dato es orientativo: nombres solo por
puesto, tiros y pases contados donde se ve el balón, físico solo con la calibración estable...
"""
from __future__ import annotations

import json
import subprocess
import urllib.request
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "web" / "data"
OUT = ROOT / "output"
SERVER = "http://localhost:8795"

MOMENT_TITLES = {"bloque_largo": "Equipo partido", "linea_desalineada": "Línea desalineada",
                 "hueco_centrales": "Hueco entre centrales", "inferioridad_balon": "Inferioridad junto al balón",
                 "salida_sin_apoyos": "Salida sin apoyos", "ataque_estrecho": "Ataque estrecho",
                 "sin_presion": "Pérdida sin presión", "repliegue_lento": "Repliegue lento",
                 "presion_inmediata": "Presión tras pérdida"}


class NotFound(ValueError):
    pass


def _matches() -> list[dict]:
    p = DATA / "matches.json"
    return json.loads(p.read_text()) if p.exists() else []


def _match(mid: str) -> dict:
    m = next((x for x in _matches() if x["id"] == mid), None)
    if not m:
        cand = [x for x in _matches() if mid.lower() in (_title(x) + " " + x["id"]).lower()]
        if len(cand) == 1:
            return cand[0]
        raise NotFound(f"No hay ningún partido «{mid}»" + (f"; ¿quisiste decir {', '.join(c['id'] for c in cand[:5])}?" if cand else ""))
    return m


def _title(m: dict) -> str:
    t = m.get("teams") or {}
    return f"{(t.get('A') or {}).get('name', 'A')} – {(t.get('B') or {}).get('name', 'B')}"


def _team_ok(team: str | None, k: str, name: str) -> bool:
    """¿El filtro de equipo («A», «City», «manchester city»...) es este equipo?"""
    if not team:
        return True
    t = team.strip().lower()
    return t == k.lower() or t in name.lower()


def _json(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


@lru_cache(maxsize=4)
def _web(mid: str) -> dict:
    from .webdata import load
    return load(mid, ROOT)


def _clock(meta: dict):
    """Segundos de vídeo → minuto del partido (texto «mm:ss»), con el marcador o el reloj de los datos oficiales."""
    from .scoreboard import match_clock
    sb = meta.get("scoreboard") or {}
    mc = meta.get("match_clock") or {}

    def f(t: float) -> str:
        c = match_clock(t, sb) if sb.get("clock") else None
        if c is None and mc.get("ko2_s") is not None:
            c = 2700 + (t - mc["ko2_s"]) if t >= mc["ko2_s"] else t
        c = t if c is None else c
        return f"{int(c // 60)}:{int(c % 60):02d}"
    return f


def list_matches(status: str | None = "ready") -> list[dict]:
    out = []
    for m in _matches():
        if status and m.get("status") != status:
            continue
        out.append(dict(id=m["id"], partido=_title(m), fecha=m.get("date"), competicion=m.get("competition"),
                        estado=m.get("status"), resultado=m.get("result"), posesion=m.get("possession")))
    return out


def _minutos(mid: str, team: str, t: dict) -> float:
    """Minutos-jugador con velocidad fiable del equipo; por debajo de 10, la web tampoco da cifras físicas (teamPace)."""
    if t.get("speed_min") is not None:
        return t["speed_min"]
    p = OUT / mid / "players.csv"                            # análisis anteriores a que se guardara en summary.json
    if not p.exists():
        return 0.0
    import csv
    with p.open(newline="") as fh:
        return sum(float(r.get("seconds_speed") or 0) for r in csv.DictReader(fh) if r.get("team") == team) / 60


def summary(mid: str) -> dict:
    m = _match(mid); mid = m["id"]
    s = _json(OUT / mid / "summary.json") or {}
    meta = _json(OUT / mid / "meta.json") or {}
    rl = _json(OUT / mid / "roles.json") or {}
    ts = _json(OUT / mid / "team_style.json") or {}
    teams = m.get("teams") or {}
    names = {k: (teams.get(k) or {}).get("name", k) for k in ("A", "B")}
    d = _web(mid)
    sh = d.get("shot_summary") or {}
    from . import posesion
    pos = posesion.resumen(posesion.contar(d["tracks"], d["possession"]), d["meta"], m)
    ts = ts if posesion.estilo(pos) else {}
    eq = {}
    for k in ("A", "B"):
        t = (s.get("teams") or {}).get(k, {})
        st = ts.get(k, {})
        eq[names[k]] = dict(
            posesion_pct=(pos["possession"] or {}).get(k), dibujo=(rl.get(k) or {}).get("formation"),
            dibujo_con_balon=(rl.get(k) or {}).get("formation_in_possession"),
            dibujo_sin_balon=(rl.get(k) or {}).get("formation_out_of_possession"),
            goles=(sh.get(k) or {}).get("goals"), tiros=(sh.get(k) or {}).get("shots"),
            a_puerta=(sh.get(k) or {}).get("on_target"), pases_completados=t.get("passes"), perdidas=t.get("turnovers"),
            distancia_medida_km=t.get("distance_km") if _minutos(mid, k, t) >= 10 else None, anchura_m=t.get("mean_width_m"), profundidad_m=t.get("mean_depth_m"),
            dominio_territorial_pct=st.get("field_tilt_pct"), entradas_ultimo_tercio=st.get("final_third_entries"),
            entradas_area=st.get("box_entries"), altura_defensa_m=(rl.get(k) or {}).get("defensive_line_m"),
            largo_bloque_m=(rl.get(k) or {}).get("block_length_m"))
    off = d.get("official") or {}
    notas = []
    if off.get("source") == "dorsales":
        notas.append("Nombres: de los dorsales que Pizarra ha leído en el vídeo, no de una alineación oficial.")
    elif off:
        notas.append(f"Alineaciones, goles y resultado: datos oficiales ({off.get('source')}).")
    gate = (meta.get("calibration_gate") or {}).get("valid_share")
    if gate is not None:
        notas.append(f"Calibración válida en el {round(100 * gate)} % de lo revisado: fuera de ahí no se cuentan datos.")
    notas.append(f"Posesión calculada sobre el {round(100 * pos['possession_share'])} % del tiempo." if pos["possession"]
                 else "Sin posesión: las equipaciones se distinguen mal o no se sabe quién tiene el balón.")
    if not ts:
        notas.append("Sin dominio territorial ni entradas: hace falta saber quién tiene el balón al menos la mitad del tiempo.")
    notas.append("Tiros y pases: solo los que se ven enteros (balón medido); por debajo de las cifras oficiales.")
    clock = _clock(d["meta"])
    goles = [dict(minuto=g.get("minute"), equipo=names.get(g["team"]), goleador=g.get("scorer"),
                  video=clock(g["frame"] / meta.get("fps", 25)) if g.get("frame") is not None else None)
             for g in off.get("goals", [])]
    return dict(id=mid, partido=_title(m), competicion=m.get("competition"), fecha=m.get("date"),
                resultado=m.get("result"), minutos_de_video=round(meta.get("frames", 0) / max(1, meta.get("fps", 25)) / 60, 1),
                equipos=eq, goles=goles, notas=notas)


def roles(mid: str, team: str | None = None) -> dict:
    """Puestos de cada equipo con su físico y el jugador (alineación oficial por puesto: orientativo)."""
    m = _match(mid); mid = m["id"]
    rl = _json(OUT / mid / "roles.json") or {}
    d = _web(mid)
    teams = m.get("teams") or {}
    out = {}
    for k in ("A", "B"):
        name = (teams.get(k) or {}).get("name", k)
        if not _team_ok(team, k, name):
            continue
        r = d.get("roles", {}).get(k) or rl.get(k) or {}
        ln = r.get("lineup_names") or {}
        out[name] = dict(dibujo=r.get("formation"), puestos=[
            dict(puesto=x["name"], jugador=ln.get(x["name"]), minutos=x.get("minutes"), distancia_m=x.get("distance_m"),
                 m_por_min=x.get("m_per_min"), m_por_min_con_balon=x.get("m_per_min_in"),
                 m_por_min_sin_balon=x.get("m_per_min_out"), alta_intensidad_m=x.get("high_intensity_m"),
                 sprints=x.get("sprints"), punta_kmh=x.get("top_speed_kmh"))
            for x in r.get("roles", [])])
    return dict(id=mid, equipos=out, notas=["El jugador de cada puesto sale de la alineación oficial emparejada por "
                                            "posición: orientativo si los jugadores cambian de sitio. El físico solo "
                                            "cuenta donde la calibración es estable."])


def players(mid: str, team: str | None = None, confirmed_only: bool = False) -> dict:
    """Jugadores con nombre (confirmado por dorsal o probable por puesto) y su tiempo y distancia medidos."""
    m = _match(mid); mid = m["id"]
    d = _web(mid); fps = d["meta"]["fps"]
    teams = m.get("teams") or {}
    agg: dict = {}
    for t in d["tracks"]:
        k = t.get("team")
        if k not in ("A", "B") or t.get("role") == "referee":
            continue
        name_t = (teams.get(k) or {}).get("name", k)
        if not _team_ok(team, k, name_t):
            continue
        for sg in t.get("pseg") or []:
            a, b, nm = sg[0], sg[1], sg[2]
            sure = bool(sg[3]) if len(sg) > 3 else False
            if not nm or (confirmed_only and not sure):
                continue
            key = (name_t, nm)
            e = agg.setdefault(key, dict(equipo=name_t, jugador=nm, segundos=0.0, distancia_m=0.0, confirmado=False))
            vis = sum(1 for kk in range(a, min(b + 1, len(t["x"]))) if t["x"][kk] is not None)
            e["segundos"] += vis / fps
            cd = t["cd"]
            e["distancia_m"] += max(0.0, (cd[min(b, len(cd) - 1)] or 0) - (cd[max(a - 1, 0)] or 0)) if a > 0 else (cd[min(b, len(cd) - 1)] or 0)
            e["confirmado"] = e["confirmado"] or sure
    rows = sorted(agg.values(), key=lambda e: (e["equipo"], -e["segundos"]))
    for e in rows:
        e["segundos"] = round(e["segundos"]); e["distancia_m"] = round(e["distancia_m"])
    return dict(id=mid, jugadores=rows, notas=["«confirmado»: nombre leído en el dorsal. Si no, probable (por su puesto).",
                                               "Tiempo y distancia: solo mientras se le ve con la calibración válida."])


def moments(mid: str, kind: str | None = None, team: str | None = None, half: int | None = None,
            limit: int = 20) -> dict:
    """Momentos tácticos detectados (fallos y aciertos), con el minuto del partido y el segundo del vídeo."""
    m = _match(mid); mid = m["id"]
    mo = (_json(OUT / mid / "moments.json") or {}).get("moments", [])
    meta = _json(OUT / mid / "meta.json") or {}
    rl = _json(OUT / mid / "roles.json") or {}
    ht = rl.get("halftime_frame"); fps = meta.get("fps", 25)
    teams = m.get("teams") or {}
    clock = _clock(_web(mid)["meta"])
    fb = m.get("feedback") or {}
    out = []
    for x in mo:
        if fb.get(x.get("id")) == "ko":
            continue                                             # descartado por el entrenador
        if kind and kind not in (x["type"], x.get("kind")) and kind.lower() not in MOMENT_TITLES.get(x["type"], "").lower():
            continue
        name_t = (teams.get(x["team"]) or {}).get("name", x["team"])
        if not _team_ok(team, x["team"], name_t):
            continue
        if half and ht:
            in_first = x["start"] < ht
            if (half == 1) != in_first:
                continue
        out.append(dict(tipo=MOMENT_TITLES.get(x["type"], x["type"]), clase=x.get("kind"), equipo=name_t,
                        minuto=clock(x["t"]), video_s=round(x["t"], 1), duracion_s=x.get("dur"), valor=x.get("value"),
                        validado=fb.get(x.get("id")) == "ok"))
    counts: dict = {}
    for x in out:
        counts[x["tipo"]] = counts.get(x["tipo"], 0) + 1
    return dict(id=mid, total=len(out), por_tipo=counts, momentos=out[:limit],
                notas=["Detectados automáticamente con las posiciones medidas; el entrenador puede validarlos o "
                       "descartarlos en la web."])


def clip(mid: str, start_s: float, end_s: float, out_path: str | None = None) -> dict:
    """Corta un trozo del vídeo (segundos de vídeo) a output/<id>/clips/. Para ver o compartir dentro del club."""
    m = _match(mid); mid = m["id"]
    meta = _json(OUT / mid / "meta.json") or {}
    video = meta.get("video_path") or str(ROOT / "uploads" / f"{mid}.mp4")
    if not (0 <= start_s < end_s) or end_s - start_s > 600:
        raise ValueError("Tramo no válido (máximo 10 minutos)")
    dst = Path(out_path) if out_path else OUT / mid / "clips" / f"{int(start_s)}-{int(end_s)}.mp4"
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", str(start_s), "-i", video, "-t", str(end_s - start_s),
                    "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-c:a", "aac", str(dst)], check=True)
    return dict(id=mid, clip=str(dst), segundos=round(end_s - start_s, 1))


def report_pdf(mid: str, team: str = "A", out_path: str | None = None) -> dict:
    """Informe en PDF (lo genera el servidor de Pizarra, que tiene que estar en marcha)."""
    m = _match(mid); mid = m["id"]
    dst = Path(out_path) if out_path else OUT / mid / f"informe_{team}.pdf"
    try:
        with urllib.request.urlopen(f"{SERVER}/api/matches/{mid}/report.pdf?team={team}", timeout=300) as r:
            dst.write_bytes(r.read())
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(f"No se pudo generar el PDF: ¿está el servidor en marcha ({SERVER})? {e}") from e
    return dict(id=mid, pdf=str(dst))


def open_url(mid: str, video_s: float | None = None) -> dict:
    m = _match(mid)
    return dict(id=m["id"], web=f"{SERVER}/partido.html?id={m['id']}", informe=f"{SERVER}/informe.html?id={m['id']}",
                nota="La web local tiene el vídeo con los datos encima; el segundo indicado se busca con la barra de tiempo."
                if video_s is not None else None)
