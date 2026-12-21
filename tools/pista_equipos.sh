#!/bin/sh
# Pista de «Revisar equipos»: propuestas del clasificador por partido -> web/data/<id>_pista_equipos.json
# Uso: sh tools/pista_equipos.sh <partido> [...]
cd "$(dirname "$0")/.." || exit 1
T=$(mktemp -d)
for id in "$@"; do
  .venv/bin/python tools/dataset_equipos.py "$id" --todos --por-tramo 4 --dst "$T" >/dev/null &&
  .venv/bin/python tools/clasificador_equipos.py "$id" --dst "$T" --json "web/data/${id}_pista_equipos.json"
done
rm -rf "$T"
