"""Servidor MCP de Pizarra (stdio, sin dependencias): Claude Code, Claude Desktop, ChatGPT o un agente local (R)
consultan los partidos analizados con las mismas funciones que la CLI (analytics/query.py).

Herramientas de solo lectura, salvo pizarra_clip (escribe un vídeo en output/<id>/clips/) y pizarra_informe_pdf
(escribe un PDF). Nada se envía fuera del ordenador. Cada respuesta incluye «notas» con lo que es orientativo:
quien la use no debe presentar como seguro lo que no lo es.

Configuración (Claude Code): archivo .mcp.json del proyecto, o
  claude mcp add pizarra -- /ruta/a/match-analytics/.venv/bin/python /ruta/a/match-analytics/tools/pizarra_mcp.py
"""
from __future__ import annotations

import io
import json
import sys
import traceback
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PROTOCOL = "2025-06-18"
INSTRUCTIONS = ("Pizarra analiza vídeos de partidos de fútbol en local. Usa estas herramientas para responder a un "
                "entrenador con datos del partido. Respeta las «notas» de cada respuesta: los nombres sin confirmar "
                "por dorsal son probables, los tiros y pases son los que se ven enteros (por debajo de los oficiales) "
                "y el físico solo cuenta donde la calibración es fiable. Cita el minuto del partido.")

S = lambda **p: {"type": "object", "properties": p, "additionalProperties": False}  # noqa: E731
PARTIDO = {"type": "string", "description": "Id del partido o parte del nombre (p. ej. «Liverpool»)"}
EQUIPO = {"type": "string", "description": "Equipo: «A», «B» o parte de su nombre"}
TOOLS = [
    dict(name="pizarra_partidos", description="Lista los partidos analizados (id, equipos, fecha, competición, resultado).",
         inputSchema=S()),
    dict(name="pizarra_resumen", description="Resumen de un partido: resultado, goles con minuto y goleador, posesión, "
         "dibujos, tiros, pases, pérdidas, anchura, profundidad, dominio territorial, altura de la defensa.",
         inputSchema={**S(partido=PARTIDO), "required": ["partido"]}),
    dict(name="pizarra_puestos", description="Puestos de cada equipo (dibujo) con su físico: minutos, distancia, m/min "
         "con y sin balón, alta intensidad, sprints, velocidad punta, y el jugador de la alineación oficial.",
         inputSchema={**S(partido=PARTIDO, equipo=EQUIPO), "required": ["partido"]}),
    dict(name="pizarra_jugadores", description="Jugadores con nombre (confirmado por dorsal o probable por puesto), "
         "tiempo a la vista y distancia medida.",
         inputSchema={**S(partido=PARTIDO, equipo=EQUIPO, solo_confirmados={"type": "boolean"}), "required": ["partido"]}),
    dict(name="pizarra_momentos", description="Momentos tácticos detectados (pérdida sin presión, línea desalineada, "
         "equipo partido, salida sin apoyos, presión tras pérdida...), con minuto del partido y segundo del vídeo.",
         inputSchema={**S(partido=PARTIDO, tipo={"type": "string", "description": "Texto del tipo, p. ej. «presión»"},
                          equipo=EQUIPO, parte={"type": "integer", "enum": [1, 2]},
                          max={"type": "integer", "minimum": 1, "maximum": 200}), "required": ["partido"]}),
    dict(name="pizarra_clip", description="Corta un tramo del vídeo (segundos de vídeo, máx. 10 min) y devuelve la ruta "
         "del archivo. Para ver una jugada concreta.",
         inputSchema={**S(partido=PARTIDO, desde_s={"type": "number"}, hasta_s={"type": "number"}),
                      "required": ["partido", "desde_s", "hasta_s"]}),
    dict(name="pizarra_informe_pdf", description="Genera el informe del partido en PDF (requiere el servidor de Pizarra "
         "en marcha) y devuelve la ruta.",
         inputSchema={**S(partido=PARTIDO, equipo={"type": "string", "enum": ["A", "B"]}), "required": ["partido"]}),
    dict(name="pizarra_enlace", description="Enlaces de la web local de Pizarra para un partido (análisis con vídeo e informe).",
         inputSchema={**S(partido=PARTIDO), "required": ["partido"]}),
]


def call(name: str, args: dict):
    from analytics import query as Q
    p = args.get("partido")
    if name == "pizarra_partidos":
        return Q.list_matches()
    if name == "pizarra_resumen":
        return Q.summary(p)
    if name == "pizarra_puestos":
        return Q.roles(p, args.get("equipo"))
    if name == "pizarra_jugadores":
        return Q.players(p, args.get("equipo"), bool(args.get("solo_confirmados")))
    if name == "pizarra_momentos":
        return Q.moments(p, args.get("tipo"), args.get("equipo"), args.get("parte"), int(args.get("max") or 20))
    if name == "pizarra_clip":
        return Q.clip(p, float(args["desde_s"]), float(args["hasta_s"]))
    if name == "pizarra_informe_pdf":
        return Q.report_pdf(p, args.get("equipo") or "A")
    if name == "pizarra_enlace":
        return Q.open_url(p)
    raise ValueError(f"Herramienta desconocida: {name}")


def handle(msg: dict) -> dict | None:
    mid, method, params = msg.get("id"), msg.get("method"), msg.get("params") or {}
    if mid is None:                                          # notificación (initialized, cancelled...): sin respuesta
        return None
    if method == "initialize":
        return dict(jsonrpc="2.0", id=mid, result=dict(
            protocolVersion=params.get("protocolVersion") or PROTOCOL,
            capabilities={"tools": {"listChanged": False}},
            serverInfo={"name": "pizarra", "version": "0.1.0"}, instructions=INSTRUCTIONS))
    if method == "ping":
        return dict(jsonrpc="2.0", id=mid, result={})
    if method == "tools/list":
        return dict(jsonrpc="2.0", id=mid, result={"tools": TOOLS})
    if method == "tools/call":
        name, args = params.get("name"), params.get("arguments") or {}
        try:
            with redirect_stdout(io.StringIO()):            # nada de la librería debe ensuciar el canal del protocolo
                res = call(name, args)
            text = json.dumps(res, ensure_ascii=False, indent=1, default=str)
            return dict(jsonrpc="2.0", id=mid, result={"content": [{"type": "text", "text": text}], "isError": False})
        except Exception as e:  # noqa: BLE001
            print(traceback.format_exc(), file=sys.stderr)
            return dict(jsonrpc="2.0", id=mid, result={"content": [{"type": "text", "text": f"Error: {e}"}], "isError": True})
    return dict(jsonrpc="2.0", id=mid, error={"code": -32601, "message": f"Método no soportado: {method}"})


def main() -> None:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            out = dict(jsonrpc="2.0", id=None, error={"code": -32700, "message": "JSON no válido"})
        else:
            out = handle(msg)
        if out is not None:
            sys.stdout.write(json.dumps(out, ensure_ascii=False) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
