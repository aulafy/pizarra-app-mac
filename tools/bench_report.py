"""Informe anónimo de un análisis para compartir con el proyecto (benchmark de la comunidad).

Solo números sobre cómo ha ido el análisis y en qué máquina: nada de vídeo, nombres de jugadores o equipos, fechas,
lugares ni rutas de archivos. Sirve para ver, con partidos de todo tipo (cámara baja, de noche, fútbol 7...), qué
falla y si un cambio mejora los resultados. Se pega en una issue «Resultado de benchmark» del repositorio.

Uso: .venv/bin/python tools/bench_report.py <id> [--json]
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.quality_report import report as quality  # noqa: E402

VERSION = 1


def _sh(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception:  # noqa: BLE001
        return ""


def machine() -> dict:
    mem = _sh(["sysctl", "-n", "hw.memsize"])
    return dict(os=f"{platform.system()} {platform.mac_ver()[0] or platform.release()}", arch=platform.machine(),
                model=_sh(["sysctl", "-n", "hw.model"]) or None,
                cpu=_sh(["sysctl", "-n", "machdep.cpu.brand_string"]) or platform.processor() or None,
                ram_gb=round(int(mem) / 2 ** 30) if mem.isdigit() else None, python=platform.python_version())


def build(clip: str) -> dict:
    out = ROOT / "output" / clip
    meta = json.loads((out / "meta.json").read_text())
    q = quality(clip)
    q.pop("clip", None)
    tr = pd.read_csv(out / "tracks.csv", usecols=["speed_kmh", "estimated", "team_label", "role"])
    tr = tr[~tr["estimated"].astype(bool) & tr["team_label"].isin(["A", "B"]) & (tr["role"] == "player")]
    v = tr["speed_kmh"].dropna()
    gate, slip, bc = meta.get("calibration_gate") or {}, meta.get("calibration_slip") or {}, meta.get("broadcast") or {}
    pos = meta.get("camera_position") or {}
    prof = meta.get("profile") or {}
    # correcciones de 1 minuto (solo cuántas): verdad del terreno para la identidad de los jugadores
    corr = None
    try:
        mm = next((m for m in json.loads((ROOT / "web" / "data" / "matches.json").read_text()) if m.get("id") == clip), {})
        names = list((mm.get("players") or {}).values())
        same = sum(names.count(n) - 1 for n in set(names))
        corr = dict(same_player_yes=same, same_player_no=len(mm.get("fix_no") or []))
    except Exception:  # noqa: BLE001
        pass
    return dict(
        report_version=VERSION,
        corrections=corr,
        pizarra_commit=_sh(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"]) or None,
        pizarra_version=((ROOT / ".version").read_text().strip().split("+")[0] if (ROOT / ".version").exists() else None),   # solo el número de versión (sin fecha de compilación)
        machine=machine(),
        video=dict(minutes=round(meta["frames"] / meta["fps"] / 60, 1), width=meta.get("width"), height=meta.get("height"),
                   fps=round(meta["fps"], 2), pitch_format=prof.get("format"), age_group=prof.get("age_group"),
                   fixed_camera=bool(meta.get("fixed_camera")), broadcast=bool(bc)),
        timing=dict(processing_s=meta.get("processing_seconds"), processing_fps=meta.get("processing_fps"),
                    frame_stride=meta.get("frame_stride")),
        quality=dict(q, calib_valid_share=gate.get("valid_share"), calib_slip_share=slip.get("slipping_share"),
                     calib_slip_median_kmh=slip.get("median_kmh"), other_camera_share=bc.get("other_camera_share"),
                     camera_position_fixed=pos.get("fixed"), camera_position_kept=pos.get("kept_share"),
                     smoothing=meta.get("calibration_smoothing"),
                     speed_kmh_p50_p90_p99=[round(float(x), 1) for x in np.percentile(v, [50, 90, 99])] if len(v) else None),
    )


def to_markdown(r: dict) -> str:
    q, v, t, m = r["quality"], r["video"], r["timing"], r["machine"]
    lines = ["### Resultado de benchmark (anónimo)", "",
             f"- Pizarra `{r['pizarra_commit']}` · {m['model'] or m['arch']} · {m['ram_gb']} GB · {m['os']}",
             f"- Vídeo: {v['minutes']} min · {v['width']}×{v['height']} a {v['fps']} fps · {v['pitch_format']} · "
             f"{'cámara fija' if v['fixed_camera'] else 'cámara que se mueve'}{' · retransmisión' if v['broadcast'] else ''}",
             f"- Tiempo: {t['processing_s']} s ({t['processing_fps']} fps de análisis)",
             f"- Calibración: control {q.get('calib')} ({q.get('calib_score')}), fotogramas válidos {q.get('calib_valid_share')}, "
             f"resbala {q.get('calib_slip_share')}, posición de cámara coherente {q.get('camera_position_kept')}"
             f"{' (cámara fija)' if q.get('camera_position_fixed') else ''}",
             f"- Jugadores situados por fotograma: mediana {q.get('jug_mediana')} / p90 {q.get('jug_p90')} de {q.get('esperados')}",
             f"- Balón medido {q.get('balon_medido')} % · situado {q.get('balon_situado')} %",
             f"- Velocidades p50/p90/p99: {q.get('speed_kmh_p50_p90_p99')} km/h · veredicto: {q.get('veredicto')}",
             "", "<details><summary>JSON</summary>", "", "```json", json.dumps(r, indent=1, ensure_ascii=False), "```",
             "", "</details>"]
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("clip"); ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    rep = build(a.clip)
    print(json.dumps(rep, indent=1, ensure_ascii=False) if a.json else to_markdown(rep))
