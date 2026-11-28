---
name: pizarra
description: Trabajar con Pizarra (análisis local de partidos de fútbol desde vídeo, sobre todo amateur). Úsalo para consultar partidos analizados (resumen, puestos y físico, jugadores, momentos tácticos), cortar clips, generar el informe PDF, analizar un vídeo nuevo, importar alineaciones oficiales o comprobar la calidad de un análisis.
---

# Pizarra

App local: análisis en Python (`analyze.py`, `analytics/`), web estática en `web/` servida por `serve.py`
(http://localhost:8795) y datos por partido en `output/<id>/` y `web/data/<id>.json`. Licencia AGPL-3.0.

## Reglas que no se rompen
1. **El vídeo no sale del ordenador.** No subas vídeos, recortes ni capturas a ningún servicio sin que la persona
   lo pida; en el fútbol amateur hay menores.
2. **No presentes como seguro lo que no lo es.** Respeta las «notas» de cada respuesta: un nombre sin dorsal
   confirmado es probable (se muestra con «?»), tiros y pases son los que se ven enteros (por debajo de los
   oficiales), el físico solo cuenta donde la calibración es estable. Mejor un hueco que un dato falso.
3. **Proponer no es actuar.** Validar o descartar momentos tácticos, cambiar nombres o el resultado lo decide el
   entrenador en la web; tú puedes proponerlo.
4. **Nada de lenguaje de apuestas** en previas ni resúmenes.
5. **No subas nada al repositorio** sin confirmación. Commits locales por defecto.

## Operaciones habituales

| Quiero… | Comando |
|---|---|
| Ver los partidos analizados | `.venv/bin/python tools/pizarra.py partidos` |
| Resumen de un partido (resultado, goles, posesión, dibujos, tiros, pases…) | `… tools/pizarra.py resumen <id o parte del nombre>` |
| Puestos y físico (m/min con y sin balón, alta intensidad, sprints) | `… tools/pizarra.py puestos <id> [--equipo NOMBRE]` |
| Jugadores con nombre y su tiempo/distancia | `… tools/pizarra.py jugadores <id> [--confirmados]` |
| Momentos tácticos | `… tools/pizarra.py momentos <id> [--tipo presión] [--equipo NOMBRE] [--parte 2]` |
| Clip de una jugada (segundos de vídeo) | `… tools/pizarra.py clip <id> <desde_s> <hasta_s>` |
| Informe PDF (servidor en marcha) | `… tools/pizarra.py informe <id> [--equipo A]` |
| Analizar un vídeo nuevo (horas en un partido entero) | `.venv/bin/python analyze.py uploads/<archivo>.mp4` o subirlo en la web |
| Importar alineaciones oficiales (partidos profesionales) | `.venv/bin/python tools/import_lineups.py <id>` |
| Calidad de un análisis (informe anónimo) | `.venv/bin/python tools/bench_report.py <id>` |
| Pruebas | `for t in tests/test_*.py; do .venv/bin/python $t; done` |

Todas las consultas aceptan `--json`. El servidor MCP (`tools/pizarra_mcp.py`, en `.mcp.json`) ofrece lo mismo como
herramientas `pizarra_*`.

## Cómo responder a un entrenador
1. Localiza el partido (`partidos`) y lee el `resumen` antes de opinar.
2. Contesta con cifras y el **minuto del partido**; si hablas de una jugada, da el segundo de vídeo y ofrece un clip.
3. Di qué es orientativo (ver regla 2) y qué no se puede saber con ese vídeo.

## Dónde está cada cosa
Ver `references/datos.md`.

## Antes de dar algo por terminado
Pruebas en verde, una comprobación real en la web si tocaste la interfaz, y una nota honesta de lo que **no** has
podido verificar.
