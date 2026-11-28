# Instalación desde cero

Dependencias que no están en el repositorio (grandes o de terceros):

| Carpeta | Origen | Versión |
|---|---|---|
| `sports/` | https://github.com/roboflow/sports | `42c80c0` (los modelos `.pt` van en `sports/examples/soccer/data/`) |
| `third_party/PnLCalib/` | https://github.com/mguti97/PnLCalib (GPL-2.0+, pesos CC BY 4.0) | `4208886` (pesos SV_kp y SV_lines en `weights/`) |
| `models_coreml/` | se genera exportando los `.pt` de `sports/` a Core ML | `player_1024.mlpackage`, `pitch_640.mlpackage` |

Entorno: Python 3.12 con `uv` (`.venv/`), `supervision==0.25.1`, `coremltools>=8`.

Exportar los modelos a Core ML (Neural Engine del Mac):

```bash
cd models_coreml && ../.venv/bin/python -c "from ultralytics import YOLO; YOLO('../sports/examples/soccer/data/football-player-detection.pt').export(format='coreml', imgsz=1024, nms=False, half=True)"
```

(renombrar el resultado a `player_1024.mlpackage`; lo mismo con `football-pitch-detection.pt` a 640 → `pitch_640.mlpackage`).
