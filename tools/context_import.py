"""Importa el contexto de un partido (clasificación, racha, historial, notas) a su ficha.

Fuentes:
  - fichero JSON con el formato de analytics/context.py:   tools/context_import.py <clip> contexto.json
  - CSV de clasificación (columnas: team, position, points, played, form, goals_for, goals_against):
        tools/context_import.py <clip> tabla.csv --team-a "England" --team-b "Japan"
  - proveedor de datos (por hacer): ver PROVIDERS. Cuando haya contrato (LaLiga, UEFA, Opta/Stats Perform,
    football-data.org…), se añade aquí una función que devuelva el mismo formato. No se guarda ninguna clave
    en el repositorio: irá en una variable de entorno.
Lo importado se valida (normalize) y se FUSIONA con lo que ya hubiera (lo nuevo manda).
Uso: .venv/bin/python tools/context_import.py <clip> <fichero> [--team-a NOMBRE --team-b NOMBRE] [--dry-run]
"""
import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analytics.context import normalize  # noqa: E402

PROVIDERS = {}   # nombre -> función(clip, ficha) -> contexto (formato de analytics/context.py). Vacío por ahora.


def from_table_csv(path: Path, name_a: str, name_b: str) -> dict:
    rows = {r["team"].strip().lower(): r for r in csv.DictReader(path.open(encoding="utf-8"))}
    teams = {}
    for k, nm in (("A", name_a), ("B", name_b)):
        r = rows.get((nm or "").strip().lower())
        if r:
            teams[k] = {"position": r.get("position"), "points": r.get("points"), "played": r.get("played"),
                        "form": r.get("form"), "season": {"goals_for": r.get("goals_for"), "goals_against": r.get("goals_against")}}
    return {"teams": teams, "source": "fichero"}


def merge(old: dict, new: dict) -> dict:
    """Lo nuevo manda, pero no borra lo que no trae."""
    out = dict(old or {})
    for k, v in (new or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = merge(out[k], v)
        elif v not in (None, "", [], {}):
            out[k] = v
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("clip"); ap.add_argument("file")
    ap.add_argument("--team-a"); ap.add_argument("--team-b"); ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    from analytics import biblioteca
    m = next((x for x in biblioteca.leer(biblioteca.PARTIDOS) if x.get("id") == a.clip), None)
    if not m:
        sys.exit(f"No existe el partido {a.clip}")
    f = Path(a.file)
    if f.suffix.lower() == ".csv":
        name_a = a.team_a or m.get("teams", {}).get("A", {}).get("name"); name_b = a.team_b or m.get("teams", {}).get("B", {}).get("name")
        new = from_table_csv(f, name_a, name_b)
    else:
        new = json.loads(f.read_text())
    ctx = normalize(merge(m.get("context") or {}, new))
    print(json.dumps(ctx, indent=1, ensure_ascii=False))
    if not a.dry_run:
        with biblioteca.editar() as ms:                    # con el archivo cerrado a los demás: no pisa lo que guarde la app
            next(x for x in ms if x.get("id") == a.clip)["context"] = ctx
        print("guardado en la ficha del partido")
