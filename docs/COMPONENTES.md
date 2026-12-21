# Componentes de Pizarra y sus licencias · Pizarra components and licences

*Español abajo · English below*

Medido en un MacBook Air M4 (noviembre de 2026). Los tamaños son en disco tras instalar. «Verificar» indica que
la licencia hay que confirmarla antes de vender o redistribuir. **Esto no es asesoramiento jurídico.**

*Measured on a MacBook Air M4 (November 2026). Sizes are on disk after installation. "Verify" means the licence
must be confirmed before selling or redistributing. **This is not legal advice.***

---

## 1. Código propio · Own code

| Componente / Component | Qué hace / What it does | Licencia / Licence | Tamaño / Size | Origen / Source |
|---|---|---|---|---|
| Pizarra (análisis, servidor, web, app de Mac) | Todo el análisis y la interfaz / All analysis and interface | AGPL-3.0 (autor: aulafy.net · learntouseai@gmail.com) | ~3 MB | este repositorio / this repository |

## 2. Imprescindible para analizar · Required for analysis

| Componente | Qué hace / What it does | Licencia / Licence | Tamaño / Size | Descarga / Download | Obligaciones / Obligations |
|---|---|---|---|---|---|
| Python 3.12 | Lenguaje / runtime | PSF-2.0 | ~80 MB | python.org · `uv` | aviso / notice |
| **Ultralytics YOLO** 8.4 | Detección de jugadores, balón y puntos del campo / detection | **AGPL-3.0** | 8 MB | PyPI `ultralytics` | **la app entera debe ser AGPL (o licencia Enterprise de Ultralytics)** / **whole app must be AGPL** |
| Modelo de jugadores · player model (`football-player-detection.pt`) | Detecta personas y balón / detects people and ball | MIT (repo roboflow/sports) · **verificar pesos** | 137 MB | Google Drive (`sports/examples/soccer/setup.sh`) | crédito / credit |
| Modelo de campo · pitch model (`football-pitch-detection.pt`) | Puntos del campo / pitch keypoints | MIT · **verificar pesos** | 140 MB | Google Drive (idem) | crédito |
| Modelo de balón · ball model (`football-ball-detection.pt`) | Búsqueda del balón con zoom / ball search | MIT · **verificar pesos** | 137 MB | Google Drive (idem) | crédito |
| Modelos Core ML (generados) · Core ML models (generated) | Los mismos, para el chip del Mac / same, for Apple silicon | como el original / as original | 130 + 133 MB | se generan en la instalación / generated at install | — |
| **SigLIP** (`google/siglip-base-patch16-224`) | Separa equipos por la camiseta / team separation | Apache-2.0 | **820 MB** | Hugging Face (se descarga en el primer análisis / downloaded on first analysis) | crédito y aviso |
| roboflow/sports (código) | Clasificador de equipos, utilidades / team classifier | MIT | <1 MB | github.com/roboflow/sports | crédito |
| supervision 0.25.1 | Seguimiento (ByteTrack), dibujo / tracking | MIT | 2 MB | PyPI | crédito |
| PyTorch 2.15 | Ejecuta los modelos / runs models | BSD-3-Clause (+ partes Apache-2.0) | 595 MB | PyPI | aviso |
| OpenCV 5.1 | Vídeo e imagen / video and image | Apache-2.0 | 66 MB | PyPI | aviso |
| transformers 5.23 | Carga SigLIP / loads SigLIP | Apache-2.0 | 61 MB | PyPI | aviso |
| NumPy, pandas, SciPy, scikit-learn | Cálculo y datos / maths and data | BSD-3-Clause | 24 + 53 + 83 + 36 MB | PyPI | aviso |
| numba + llvmlite, UMAP | Agrupación de colores / colour clustering | BSD-2/3 | 20 + 125 + 2 MB | PyPI | aviso |
| coremltools 9 | Modelos en el Neural Engine | BSD-3-Clause | 19 MB | PyPI | aviso |
| Pillow, matplotlib | Imágenes y gráficos / images and charts | MIT-CMU (HPND) · PSF-based | 12 + 28 MB | PyPI | aviso |
| pywebview 6.2, PyObjC 13 | Ventana de la app de Mac / Mac app window | BSD-3-Clause · MIT | 2 MB + | PyPI | aviso |
| tqdm, gdown | Progreso, descargas / progress, downloads | MPL-2.0 + MIT · MIT | <1 MB | PyPI | aviso |
| ffmpeg 9.0 (paquete imageio-ffmpeg 0.8.2) | Conversión de vídeo / video conversion | GPL (compilación con libx264), compatible con AGPL-3.0 | 51 MB | va dentro de la app (PyPI `imageio-ffmpeg`) | aviso y licencia GPL / notice and GPL licence |
| Apple Vision | Lectura del marcador de TV / scoreboard OCR | API del sistema / system API | — | macOS | — |
| WebKit | Ventana de la app / app window | sistema (LGPL/BSD) | — | macOS | — |

**Total imprescindible / required total:** ~3,3 GB (entorno 1,8 GB + modelos ~0,7 GB + SigLIP 0,8 GB). Los `.pt`
originales (414 MB) solo hacen falta para generar los Core ML y se pueden borrar después.

## 3. Opcional · Optional

| Componente | Qué hace | Licencia | Tamaño | Descarga | Obligaciones |
|---|---|---|---|---|---|
| **Qwen3-VL-4B-Instruct (4 bits, MLX)** | Lee dorsales / reads shirt numbers | Apache-2.0 | **2,9 GB** | Hugging Face `mlx-community/Qwen3-VL-4B-Instruct-4bit` (copia en las Releases, `modelos-v1`) | crédito y aviso |
| MLX 0.32 + mlx-vlm 0.8 | Ejecuta Qwen en el Mac | MIT | 234 + 43 MB | PyPI | aviso |
| Google Chrome | Genera el PDF del informe (si no está, se usa la impresión) / report PDF | propietaria (del usuario) | — | ya instalado por el usuario | no se distribuye |

| WASB-SBDT (código del modelo HRNet, `analytics/wasb_hrnet.py`) | Segunda opinión para el balón en los huecos / ball second opinion | MIT (NTT Communications, aviso incluido) | <1 MB | github.com/nttcom/WASB-SBDT | aviso MIT |
| Pesos de WASB para fútbol (`wasb_soccer_best.pth.tar`) | Idem | **No comercial**: entrenados con ISSIA («available for non-commercial research in video signal processing only», pspagnolo.jimdofree.com/download) | 6 MB | Google Drive del repositorio | **No se distribuyen**; solo pruebas internas con los pesos en `models/`. Para usarlo de verdad: reentrenar WASB con datos propios o con licencia abierta |

## 4. No forma parte de la app · Not part of the app

| Componente | Uso | Licencia | Por qué no va / Why it's out |
|---|---|---|---|
| PnLCalib | Experimento de calibración | GPL-2.0 (pesos CC BY 4.0) | no lo usa el análisis normal |
| Breeze (voces) | Vídeos privados de demostración | **no comercial** | no se puede usar en producto |
| Kokoro-82M | Voces para vídeos públicos | Apache-2.0 | solo vídeos promocionales |
| faster-whisper | Comprobar narraciones | MIT | solo herramientas internas |
| Datos de ESPN (alineaciones) | Pruebas internas | sin licencia de uso comercial | fuera de la versión pública |
| Vídeos profesionales (Premier League, etc.) | Pruebas internas | derechos de terceros | nunca se distribuyen |

## 5. Dónde están los modelos · Where the models are hosted

En las **Releases de GitHub** del repositorio (etiqueta `modelos-v1`), con su suma SHA-256. La app los descarga sola
con el botón «Descargar modelos»; el lector de dorsales va en dos trozos de < 2 GB (límite de GitHub) que la app
junta. Cada archivo conserva la licencia de su autor (tabla de arriba).

*In the repository's **GitHub Releases** (tag `modelos-v1`), with SHA-256 checksums. The app downloads them itself
with the "Download models" button; the shirt-number reader comes in two parts under 2 GB (GitHub's limit) that the
app joins. Each file keeps its author's licence (table above).*

**Pendiente antes de publicar:** confirmar con Roboflow la licencia de los pesos de sus modelos (detector y campo).

## Cómo se ha medido · How this was measured

`du -sh` sobre `site-packages` y los modelos; licencias de los metadatos de PyPI (`importlib.metadata`) y de los
repositorios de origen. Volver a medir al actualizar dependencias.
