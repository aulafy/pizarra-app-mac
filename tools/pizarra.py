"""CLI de Pizarra: consultar los partidos analizados desde la terminal (o desde un agente: Claude Code, R...).

Uso:
  .venv/bin/python tools/pizarra.py partidos
  .venv/bin/python tools/pizarra.py resumen <id|texto>
  .venv/bin/python tools/pizarra.py puestos <id> [--equipo NOMBRE]
  .venv/bin/python tools/pizarra.py jugadores <id> [--equipo NOMBRE] [--confirmados]
  .venv/bin/python tools/pizarra.py momentos <id> [--tipo TEXTO] [--equipo NOMBRE] [--parte 1|2] [--max N]
  .venv/bin/python tools/pizarra.py clip <id> <desde_s> <hasta_s> [--salida RUTA]
  .venv/bin/python tools/pizarra.py informe <id> [--equipo A|B] [--salida RUTA]
  .venv/bin/python tools/pizarra.py web <id>
Añade --json para la salida en JSON.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analytics import query as Q  # noqa: E402


def text(o, indent=0) -> str:
    pad = "  " * indent
    if isinstance(o, dict):
        lines = []
        for k, v in o.items():
            if v in (None, [], {}):
                continue
            if isinstance(v, (dict, list)):
                lines.append(f"{pad}{k}:"); lines.append(text(v, indent + 1))
            else:
                lines.append(f"{pad}{k}: {v}")
        return "\n".join(lines)
    if isinstance(o, list):
        if o and all(isinstance(x, dict) for x in o):
            return "\n".join(f"{pad}- " + " · ".join(f"{k} {v}" for k, v in x.items() if v not in (None, "", [])) for x in o)
        return "\n".join(f"{pad}- {x}" for x in o)
    return f"{pad}{o}"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="pizarra", description="Consultas sobre los partidos analizados con Pizarra")
    p.add_argument("--json", action="store_true")
    sp = p.add_subparsers(dest="cmd", required=True)
    sp.add_parser("partidos")
    for c in ("resumen", "web"):
        sp.add_parser(c).add_argument("id")
    a = sp.add_parser("puestos"); a.add_argument("id"); a.add_argument("--equipo")
    a = sp.add_parser("jugadores"); a.add_argument("id"); a.add_argument("--equipo"); a.add_argument("--confirmados", action="store_true")
    a = sp.add_parser("momentos"); a.add_argument("id"); a.add_argument("--tipo"); a.add_argument("--equipo")
    a.add_argument("--parte", type=int, choices=[1, 2]); a.add_argument("--max", type=int, default=20)
    a = sp.add_parser("clip"); a.add_argument("id"); a.add_argument("desde", type=float); a.add_argument("hasta", type=float)
    a.add_argument("--salida")
    a = sp.add_parser("informe"); a.add_argument("id"); a.add_argument("--equipo", default="A"); a.add_argument("--salida")
    a = p.parse_args(argv)
    try:
        if a.cmd == "partidos":
            r = Q.list_matches()
        elif a.cmd == "resumen":
            r = Q.summary(a.id)
        elif a.cmd == "puestos":
            r = Q.roles(a.id, a.equipo)
        elif a.cmd == "jugadores":
            r = Q.players(a.id, a.equipo, a.confirmados)
        elif a.cmd == "momentos":
            r = Q.moments(a.id, a.tipo, a.equipo, a.parte, a.max)
        elif a.cmd == "clip":
            r = Q.clip(a.id, a.desde, a.hasta, a.salida)
        elif a.cmd == "informe":
            r = Q.report_pdf(a.id, a.equipo, a.salida)
        else:
            r = Q.open_url(a.id)
    except (Q.NotFound, ValueError, RuntimeError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 2
    print(json.dumps(r, ensure_ascii=False, indent=1) if a.json else text(r))
    return 0


if __name__ == "__main__":
    sys.exit(main())
