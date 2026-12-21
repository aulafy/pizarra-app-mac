"""Informe de calidad de un análisis, sin etiquetas: ¿se puede fiar uno de lo que ve en pantalla?

Por partido:
  - calibración: puntuación del control de líneas (analytics/calib_check)
  - jugadores situados por fotograma (mediana y p90) frente a los que debería haber (perfil: 2 × jugadores)
  - fotogramas con jugadores situados; cobertura del balón (medido y situado)
  - equilibrio entre equipos (proporción de detecciones A/B) y fragmentación (identidades por jugador esperado)
  - veredicto: OK / revisar, con el motivo
Uso: .venv/bin/python tools/quality_report.py [clip ...]   (sin clips: todos los partidos listos)
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analytics.profile import from_meta  # noqa: E402


def report(clip: str) -> dict:
    out = ROOT / "output" / clip
    meta = json.loads((out / "meta.json").read_text())
    P = from_meta(meta)
    tr = pd.read_csv(out / "tracks.csv", usecols=["frame", "track_id", "team_label", "role", "estimated"])
    tr = tr[~tr["estimated"].astype(bool) & tr["role"].isin(["player", "goalkeeper"])]
    per = tr.groupby("frame").size()
    n = meta["frames"]
    expected = 2 * P.players
    teams = tr["team_label"].value_counts(normalize=True)
    ids = tr["track_id"].nunique()
    cc = meta.get("calibration_check") or {}
    r = dict(clip=clip, formato=P.format, calib=cc.get("label"), calib_score=cc.get("score"),
             jug_mediana=int(per.median()) if len(per) else 0, jug_p90=int(per.quantile(0.9)) if len(per) else 0,
             esperados=expected, fotogramas_con_jugadores=round(len(per) / max(1, n), 2),
             balon_medido=meta.get("ball_measured_pct"), balon_situado=meta.get("ball_located_pct"),
             equipo_A=round(float(teams.get("A", 0)), 2), identidades_por_jugador=round(ids / expected, 1))
    from analytics.encuadre import encuadre
    enc = meta.get("encuadre") or encuadre(pd.read_csv(out / "detections.csv", usecols=["y1", "y2"]), meta["height"])
    r["altura_jugador"] = enc["altura_jugador"]
    why = []
    if enc["cercano"]:
        why.append("plano demasiado cercano (cámara en mano o a ras de campo): no sirve para métricas")
    if cc.get("label") in ("mala", "dudosa"):
        why.append(f"calibración {cc.get('label')}")
    if r["jug_p90"] < 0.5 * expected:
        why.append("pocos jugadores situados")
    if r["fotogramas_con_jugadores"] < 0.6:
        why.append("muchos fotogramas sin jugadores")
    if (r["balon_situado"] or 0) < 50:
        why.append("balón poco localizado")
    if not 0.3 <= r["equipo_A"] <= 0.7:
        why.append("equipos desequilibrados")
    r["veredicto"] = "OK" if not why else "revisar: " + ", ".join(why)
    return r


if __name__ == "__main__":
    clips = sys.argv[1:]
    if not clips:
        ms = json.loads((ROOT / "web" / "data" / "matches.json").read_text())
        clips = [m["id"] for m in ms if m.get("status") == "ready" and not m.get("demo")
                 and (ROOT / "output" / m["id"] / "tracks.csv").exists()]
    rows = [report(c) for c in clips]
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(df.to_string(index=False))
