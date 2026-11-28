"""Panel público de calidad a partir de los informes anónimos que envían los clubes («Enviar informe anónimo»).

Lee una carpeta con los informes (archivos .json, o correos guardados como .txt/.eml con el JSON dentro), descarta
duplicados (report_id) y genera una página HTML estática: cuántos partidos, y por tipo de cámara y formato, qué parte
del vídeo tiene calibración fiable, jugadores situados, identidades por jugador y balón. Para publicarla (GitHub
Pages) y saber dónde falla Pizarra. Solo números: los informes no traen vídeo, nombres ni lugares.

Uso: .venv/bin/python tools/reports_dashboard.py carpeta_informes [--out docs/panel.html]
"""
from __future__ import annotations

import argparse
import html
import json
import re
import statistics as st
import time
from collections import defaultdict
from pathlib import Path


def load(folder: Path) -> list[dict]:
    out, seen = [], set()
    for f in sorted(folder.rglob("*")):
        if f.suffix.lower() not in (".json", ".txt", ".eml") or not f.is_file():
            continue
        txt = f.read_text(errors="ignore")
        if txt.lstrip().startswith("["):                     # exportación del receptor (server/report-receiver)
            try:
                for r in json.loads(txt):
                    if isinstance(r, dict) and r.get("report_version") and r.get("report_id") not in seen:
                        seen.add(r.get("report_id")); out.append(r)
                continue
            except json.JSONDecodeError:
                pass
        m = re.search(r"\{.*\"report_version\".*\}", txt, re.S)  # informe de calidad o de evaluación federada
        if not m:
            continue
        try:
            r = json.loads(m.group(0))
        except json.JSONDecodeError:
            continue
        rid = r.get("report_id") or f.name
        if rid in seen:
            continue
        seen.add(rid); out.append(r)
    return out


def camera_kind(r: dict) -> str:
    q, v = r.get("quality", {}), r.get("video", {})
    if v.get("broadcast"):
        return "Retransmisión TV"
    if q.get("camera_position_fixed"):
        return "Cámara fija que gira (trípode, mástil, Veo…)"
    return "Cámara que se mueve (a mano, operador)"


def med(xs):
    xs = [x for x in xs if isinstance(x, (int, float))]
    return round(st.median(xs), 2) if xs else None


def federated(reports: list[dict]) -> str:
    """Tabla de la evaluación federada: por modelo, suma de fotogramas de todos los clubes y aciertos ponderados."""
    agg = defaultdict(lambda: dict(frames=0, cal=0, u1=0.0, u2=0.0, clubs=0))
    for r in reports:
        if r.get("kind") != "federated_eval":
            continue
        for name, v in (r.get("results") or {}).items():
            a = agg[name]; n = v.get("frames") or 0
            a["frames"] += n; a["cal"] += n - (v.get("no_calibration") or 0); a["clubs"] += 1
            a["u1"] += (v.get("under_1m") or 0) * n; a["u2"] += (v.get("under_2m") or 0) * n
    if not agg:
        return ""
    rows = "".join(f"<tr><td>{html.escape(k)}</td><td class='n'>{v['clubs']}</td><td class='n'>{v['frames']}</td>"
                   f"<td class='n'>{round(100 * v['cal'] / max(1, v['frames']))} %</td>"
                   f"<td class='n'>{round(100 * v['u1'] / max(1, v['frames']))} %</td><td class='n'>{round(100 * v['u2'] / max(1, v['frames']))} %</td></tr>"
                   for k, v in sorted(agg.items(), key=lambda kv: -kv[1]["u1"] / max(1, kv[1]["frames"])))
    return f"""<h2 style="font-size:18px;margin:28px 0 4px">Evaluación federada de modelos</h2>
<p>Cada club prueba los modelos en su Mac con los puntos que marcó a mano; solo envía el resultado.</p>
<div class="wrap"><table><tr><th>Modelo</th><th>Clubes</th><th>Fotogramas</th><th>Calibra</th><th>Error &lt; 1 m</th><th>Error &lt; 2 m</th></tr>{rows}</table></div>"""


def gps(reports: list[dict]) -> str:
    """Error físico contra el GPS de los clubes (tools/gps_compare.py), por tipo de cámara."""
    by = defaultdict(list)
    for r in reports:
        if r.get("kind") == "gps_eval" and r.get("distance_error_pct") is not None:
            by[r.get("camera") or "?"].append(r)
    if not by:
        return ""
    names = {"fija": "Cámara fija que gira", "movil": "Cámara que se mueve", "tv": "Retransmisión TV"}
    rows = "".join(f"<tr><td>{html.escape(names.get(k, k))}</td><td class='n'>{len(v)}</td>"
                   f"<td class='n'>{med([abs(x['distance_error_pct']) for x in v])} %</td>"
                   f"<td class='n'>{med([abs(x.get('top_error_kmh') or 0) for x in v])} km/h</td></tr>" for k, v in by.items())
    return f"""<h2 style="font-size:18px;margin:28px 0 4px">Comparación con GPS</h2>
<p>Clubes que llevan chaleco o reloj GPS comparan, en los mismos segundos, la distancia y la punta de Pizarra con su GPS.</p>
<div class="wrap"><table><tr><th>Cámara</th><th>Jugadores comparados</th><th>Error de distancia (mediana)</th><th>Error de punta (mediana)</th></tr>{rows}</table></div>"""


def build(reports: list[dict]) -> str:
    fed = federated(reports) + gps(reports)
    reports = [r for r in reports if r.get("kind") not in ("federated_eval", "gps_eval")]
    groups = defaultdict(list)
    for r in reports:
        groups[(camera_kind(r), (r.get("video", {}).get("pitch_format") or "?").upper())].append(r)
    rows = []
    for (kind, fmt), rs in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        q = [r.get("quality", {}) for r in rs]
        valid = [(x.get("calib_valid_share") or 0) * (x.get("camera_position_kept") or 1) for x in q]
        rows.append(dict(kind=kind, fmt=fmt, n=len(rs), valid=med(valid),
                         players=med([100 * x["jug_mediana"] / x["esperados"] for x in q if x.get("jug_mediana") is not None and x.get("esperados")]),
                         ids=med([x.get("identidades_por_jugador") for x in q]), ball=med([x.get("balon_situado") for x in q]),
                         fps=med([r.get("timing", {}).get("processing_fps") for r in rs])))

    def bar(v, scale=1.0, good=0.7):
        if v is None:
            return "—"
        w = max(2, min(100, round(100 * v / scale)))
        cls = "ok" if v / scale >= good else "mid" if v / scale >= good / 2 else "bad"
        return f'<span class="bar {cls}" style="width:{w}%"></span><span class="num">{v:g}</span>'
    trs = "\n".join(
        f"<tr><td>{html.escape(r['kind'])}</td><td>{r['fmt']}</td><td class='n'>{r['n']}</td>"
        f"<td>{bar(round(100 * r['valid']) if r['valid'] is not None else None, 100)}</td>"
        f"<td>{bar(round(r['players']) if r['players'] is not None else None, 100)}</td><td class='n'>{r['ids'] if r['ids'] is not None else '—'}</td>"
        f"<td>{bar(r['ball'], 100)}</td><td class='n'>{r['fps'] if r['fps'] is not None else '—'}</td></tr>" for r in rows)
    total = len(reports)
    return f"""<!doctype html><html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Pizarra · calidad en partidos reales</title>
<style>
:root{{--bg:#0b0f0d;--fg:#e8efe9;--mut:#93a39a;--line:#26322b;--ok:#9be26b;--mid:#eab308;--bad:#ef4444}}
@media (prefers-color-scheme: light){{:root{{--bg:#fbfcfb;--fg:#0f1712;--mut:#5b6b62;--line:#dfe6e1}}}}
body{{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif;padding:24px 16px}}
main{{max-width:1000px;margin:0 auto}} h1{{font-size:24px;margin:0 0 4px}} p{{color:var(--mut)}}
.wrap{{overflow-x:auto}} table{{border-collapse:collapse;width:100%;min-width:720px}}
th,td{{text-align:left;padding:8px 10px;border-bottom:1px solid var(--line);vertical-align:middle}} td{{white-space:nowrap}} td:first-child{{white-space:normal}}
th{{font-size:12px;color:var(--mut);font-weight:600}} td.n{{font-variant-numeric:tabular-nums}}
.bar{{display:inline-block;height:8px;border-radius:4px;vertical-align:middle;margin-right:8px;max-width:120px}}
.bar.ok{{background:var(--ok)}} .bar.mid{{background:var(--mid)}} .bar.bad{{background:var(--bad)}}
.num{{font-variant-numeric:tabular-nums}} footer{{margin-top:24px;color:var(--mut);font-size:13px}}
</style></head><body><main>
<h1>Cómo funciona Pizarra en partidos reales</h1>
<p>{total} partidos analizados por clubes con su propio Mac, a partir de informes anónimos (solo números, sin vídeo ni
nombres). Medianas por tipo de cámara y formato. Actualizado el {time.strftime('%d/%m/%Y')}.</p>
<div class="wrap"><table>
<tr><th>Cámara</th><th>Formato</th><th>Partidos</th><th>Vídeo con datos fiables (%)</th><th>Jugadores situados (% de los que juegan)</th>
<th>Identidades por jugador</th><th>Balón situado (%)</th><th>Velocidad de análisis (fps)</th></tr>
{trs}
</table></div>
<p><b>Cómo leerlo:</b> «vídeo con datos fiables» es la parte del partido en que el campo se reconoce bien (en el resto
Pizarra no da cifras); «identidades por jugador», en cuántos tramos sale partido cada jugador (1 sería perfecto).</p>
{fed}
<footer>Pizarra · software libre (AGPL-3.0) · aulafy.net</footer>
</main></body></html>"""


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("folder", type=Path)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "docs" / "panel.html")
    a = ap.parse_args()
    reps = load(a.folder)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(build(reps))
    print(f"{len(reps)} informes → {a.out}")
