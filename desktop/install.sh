#!/bin/zsh
# Instala Pizarra en un Mac con chip Apple (M1 o posterior) desde una copia de este proyecto, y crea Pizarra.app.
# Pasos: uv + Python 3.12 → entorno .venv con las dependencias → código de roboflow/sports y sus modelos →
# modelos exportados a Core ML (Neural Engine) → Pizarra.app en ~/Applications.
# La lectura de dorsales (modelo de visión, 2,9 GB) es opcional: desktop/install.sh --dorsales
# Uso: cd carpeta/del/proyecto && desktop/install.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
paso() { print -P "\n%B▸ $1%b"; }

[ "$(uname -m)" = "arm64" ] || { echo "Pizarra necesita un Mac con chip Apple (M1 o posterior)."; exit 1; }

paso "uv y Python 3.12"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
[ -x .venv/bin/python ] || uv venv --python 3.12 .venv

paso "Dependencias (unos minutos la primera vez)"
uv pip install --python .venv/bin/python -r requirements.txt pywebview gdown imageio-ffmpeg   # ffmpeg va incluido (no hace falta Homebrew)

if [ -d models/player_1024.mlpackage ] && [ -d models/pitch_640.mlpackage ]; then
  paso "Modelos ya colocados en models/ (MODELOS.md): no se descargan ni se convierten"
  [ -d sports ] || git clone -q https://github.com/roboflow/sports.git sports
  git -C sports checkout -q 42c80c0 || true
else
paso "Código y modelos de roboflow/sports"
[ -d sports ] || git clone https://github.com/roboflow/sports.git sports
git -C sports checkout -q 42c80c0 || true
D=sports/examples/soccer/data; mkdir -p "$D"
[ -f "$D/football-player-detection.pt" ] || .venv/bin/gdown -O "$D/football-player-detection.pt" "https://drive.google.com/uc?id=17PXFNlx-jI7VjVo_vQnB1sONjRyvoB-q"
[ -f "$D/football-pitch-detection.pt" ] || .venv/bin/gdown -O "$D/football-pitch-detection.pt" "https://drive.google.com/uc?id=1Ma5Kt86tgpdjCTKfum79YMgNnSjcoOyf"
[ -f "$D/football-ball-detection.pt" ] || .venv/bin/gdown -O "$D/football-ball-detection.pt" "https://drive.google.com/uc?id=1isw4wx-MK9h9LMr36VvIWlJD6ppUvw7V"

paso "Modelos para el Neural Engine (Core ML)"
mkdir -p models_coreml
export_ml() {  # $1 modelo .pt, $2 tamaño, $3 nombre final
  [ -d "models_coreml/$3" ] && return
  .venv/bin/python -c "from ultralytics import YOLO; YOLO('$1').export(format='coreml', imgsz=$2, nms=False, half=True)"
  mv "${1%.pt}.mlpackage" "models_coreml/$3"
}
export_ml "$D/football-player-detection.pt" 1024 player_1024.mlpackage
export_ml "$D/football-pitch-detection.pt" 640 pitch_640.mlpackage
fi

if [[ "${1:-}" == "--dorsales" ]]; then
  paso "Lectura de dorsales (modelo de visión local, ~5 GB)"
  [ -x .venv-vlm/bin/python ] || uv venv --python 3.12 .venv-vlm
  uv pip install --python .venv-vlm/bin/python mlx-vlm opencv-python-headless pillow
  .venv-vlm/bin/python -c "from mlx_vlm import load; load('mlx-community/Qwen3-VL-4B-Instruct-4bit')"
fi

mkdir -p web/data uploads output
[ -f web/data/matches.json ] || echo "[]" > web/data/matches.json

paso "Pizarra.app"
desktop/build_app.sh
print -P "\n%BListo.%b Abre Pizarra desde ~/Applications (o Spotlight: «Pizarra»)."
