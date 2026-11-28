# Datos de Pizarra

- `web/data/matches.json`: ficha de cada partido (equipos, colores, fecha, competición, resultado, comentarios del
  entrenador sobre momentos: `feedback`).
- `output/<id>/meta.json`: vídeo, calibración (`calibration_gate`, `calibration_slip`), retransmisión, balón medido.
- `output/<id>/tracks.csv`: posición (m) y velocidad por fotograma y track; `estimated` = hueco interpolado.
- `output/<id>/summary.json`, `roles.json` (dibujo y puestos con físico), `moments.json`, `shots.json`,
  `passes.json`, `team_style.json`, `official.json` (alineaciones oficiales, si se importaron), `numbers.json`
  (dorsales leídos).
- `web/data/<id>.json`: lo que carga la web (tracks compactos: `analytics/webdata.py` los expande).
- Campo: x de 0 a 105 m (portería a portería), y de 0 a 68 m, con y = 68 en la banda de la cámara.
- Consultas: `analytics/query.py` (CLI `tools/pizarra.py`, MCP `tools/pizarra_mcp.py`).
