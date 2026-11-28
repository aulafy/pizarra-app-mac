"""Servidor MCP de Pizarra: protocolo (initialize, tools/list, tools/call, errores) sin tocar datos reales."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import pizarra_mcp as M  # noqa: E402

r = M.handle({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}})
assert r["result"]["serverInfo"]["name"] == "pizarra" and "tools" in r["result"]["capabilities"]
assert M.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
names = [t["name"] for t in M.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})["result"]["tools"]]
assert {"pizarra_partidos", "pizarra_resumen", "pizarra_momentos", "pizarra_clip"} <= set(names)
r = M.handle({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "pizarra_partidos", "arguments": {}}})
assert r["result"]["isError"] is False and isinstance(json.loads(r["result"]["content"][0]["text"]), list)
r = M.handle({"jsonrpc": "2.0", "id": 4, "method": "tools/call",
              "params": {"name": "pizarra_resumen", "arguments": {"partido": "no-existe-xyz"}}})
assert r["result"]["isError"] is True
assert M.handle({"jsonrpc": "2.0", "id": 5, "method": "otro"})["error"]["code"] == -32601
print("ok mcp")
