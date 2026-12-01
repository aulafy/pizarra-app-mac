# Análisis del movimiento (experimental)

> **Fase inicial de desarrollo.** Las cifras se estiman en 2D a partir de vídeo, son aproximadas y pueden tener errores
> importantes. **No es un producto sanitario**: no sirve para diagnosticar, prevenir ni tratar lesiones ni para tomar
> decisiones médicas. Todo se calcula en local; si el vídeo es de menores, no compartas los informes sin permiso.

Estudia el gesto de un jugador en un tramo corto en el que se le vea grande (carrera, golpeo, aterrizajes): ángulos de
rodilla, cadera y tobillo, inclinación del tronco, apoyos, cadencia y asimetría izquierda/derecha, con un informe HTML
local (vídeo con esqueleto y gráficas sincronizadas).

## Uso

En la app: en un partido, selecciona al jugador en el vídeo (opcional) y pulsa **Movimiento · experimental**; elige
el tramo (hasta 20 s) y pulsa «Analizar tramo». Los informes se guardan en `web/data/movimiento/<partido>/`.

Desde la terminal:

```bash
.venv/bin/python -m analytics.movimiento.analizar clip.mp4 --inicio 437 --fin 441 --nombre prueba
.venv/bin/python -m analytics.movimiento.analizar --partido output/<id> --track 12 --inicio 3 --fin 9
```

Pruebas: `tests/test_movimiento_metricas.py` (carrera sintética) y `tests/test_movimiento_fases.py` (salto y golpeo sintéticos).

## Cómo funciona

| Paso | Archivo | Detalle |
|---|---|---|
| Detección de la persona | `pose2d.py` | YOLOX-m (Human-Art) en ONNX, CPU. Detector cada 5 fotogramas; entre medias, caja a partir de la pose anterior; reenganche ~1 s si se pierde. Con `--partido` usa las cajas del track de Pizarra. |
| Pose 2D | `pose2d.py` | RTMPose-m Halpe26 (26 puntos: los 17 de COCO + cabeza, cuello, pelvis, talones y dedos), onnxruntime con CoreML. ~9 fps en el Mac con un clip 1080p. |
| Limpieza | `metricas.py` | Corrección de cambios izquierda/derecha por continuidad, descarte de puntos con confianza < 0,3, relleno de huecos < 0,25 s, Savitzky-Golay (≈0,2 s), descarte de ángulos fuera de rango posible. |
| Vista de la cámara | `metricas.py` | Anchura hombros+caderas / altura del tronco → lateral, oblicua o frontal, por fotograma. |
| Métricas | `metricas.py` | Flexión de rodilla, cadera y tobillo (talón–dedo gordo), inclinación del tronco, ángulo frontal de rodilla (FPPA con signo), apoyos por pie, tiempo de contacto, cadencia, asimetría I/D (índice de simetría). Confianza por articulación. |
| Contacto del pie | `metricas.py` | Idea tomada de los sistemas de captura con vídeo: durante un apoyo el pie no patina. Se fija con un ajuste lineal por apoyo (solo para el dibujo). |
| Cortes de plano | `pose2d.py` | Pico aislado de diferencia entre fotogramas (grises + color). Si hay un corte en el primer medio segundo, empieza tras él; si no, se detiene y lo avisa. Detecta los cortes secos de TV; no los fundidos. No salta con paneos rápidos ni con primeros planos muy movidos. |
| Gestos | `fases.py` | **Golpeo**: pico de velocidad del pie (≥ 6 alturas corporales/s respecto a la pelvis) con el otro pie apoyado → armado (flexión máx. de rodilla en los 0,4 s previos) e impacto; rodilla y cadera de la pierna que golpea, rodilla y ángulo frontal de la de apoyo, tronco. **Aterrizaje**: vuelo 0,2–1 s con los dos pies claramente en el aire y subida de pelvis → contacto inicial, desfase entre pies, flexión máx. en 0,6 s, ángulo frontal de rodilla y tronco. Marcados en las gráficas. |
| Informe | `informe.py` | HTML autónomo (sin nada de internet), vídeo con esqueleto, gráficas por articulación sincronizadas con el vídeo (sombreado = vista no válida para esa métrica), tablas de asimetría y apoyos, avisos de calidad. |

## Limitaciones (léelas antes de usar las cifras)

- **2D, no 3D.** Todo se mide en el plano de la imagen. Las flexiones solo se parecen a las sagitales reales con el
  jugador de perfil y a la altura de la cámara; el ángulo frontal de rodilla (FPPA) solo con el jugador de frente o de espaldas. Con
  vista oblicua el error puede ser de decenas de grados. El informe sombrea los fotogramas donde la vista no vale.
- **Sin elevación a 3D.** Se descartó a propósito: MotionBERT (código Apache-2.0) y VideoPose3D (CC BY-NC) se
  entrenan con Human3.6M, cuya licencia es solo para investigación no comercial; además, con una cámara amateur que se
  mueve y hace zoom, la profundidad estimada añadiría error sin control. Si algún día hace falta 3D de verdad: dos
  móviles sincronizados (p. ej. el enfoque de OpenCap) y no un modelo que la adivine.
- **Cámara amateur.** Por debajo de ~300 px de altura del jugador los ángulos tienen mucho error (lo avisa el informe).
  En vídeos de partido grabados desde la grada los jugadores miden 50–150 px: sirven para cadencia aproximada, no para
  ángulos. Además el detector de jugadores de Pizarra pierde a menudo a los jugadores muy cercanos a la cámara, así que
  con `--partido` solo saldrán los de tamaño medio; para clips cercanos usa la entrada de vídeo suelto.
- **Pies.** Talón y dedos son los puntos menos fiables (pequeños, botas oscuras, desenfoque): el tobillo es la métrica
  más ruidosa. Tiempo de contacto con resolución de un fotograma (±33 ms a 30 fps); a 25–30 fps el contacto de un
  sprint (~100–150 ms) son 3–4 fotogramas, así que la cifra es aproximada. Mejor grabar a 60–120 fps.
- **Apoyos.** Detección heurística (pie cerca del suelo local y casi quieto en vertical). Funciona en carrera
  continua; en regates, giros o con el balón da apoyos largos o dobles. Con < 3 apoyos por pie la asimetría no sirve.
- **Izquierda/derecha.** El modelo a veces las confunde de perfil; se corrige por continuidad, pero revisa el vídeo.
- **Cortes de plano.** Se detectan los secos (probado en un resumen de TV: corta en 183,28 s); los fundidos no.
- **Gestos de frente frente a perfil.** En el salto sintético visto de frente, una flexión real de 70° se ve como
  23° de ángulo frontal y casi nada de flexión: de frente no se mide la flexión, de perfil no se mide el ángulo frontal.
- Suavizado y confianza: con el muñeco sintético la flexión en el contacto sale ~6° por encima de la real (el filtro
  redondea el cambio brusco al apoyar); cadencia y tiempo de contacto salen exactos.

## Modelos y licencias

Pesos en `models/movimiento/`: se descargan desde la app (página «Movimiento», botón «Descargar modelos», grupo `movimiento` de `analytics/models_manifest.json`). Fuente oficial OpenMMLab, exportados por ellos a
ONNX; solo se cargan grafos ONNX con onnxruntime, sin ejecutar código de terceros.

| Archivo | Licencia | Fuente | SHA-256 |
|---|---|---|---|
| `rtmpose-m_simcc-body7_pt-body7-halpe26_700e-256x192-4d3e73dd_20230605.onnx` | Apache-2.0 (MMPose) | `https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-m_simcc-body7_pt-body7-halpe26_700e-256x192-4d3e73dd_20230605.zip` | `26f3a19e61304a600dfb82d1001d41d24343b89fc70a33ffc84657e0b0bf2ecf` |
| `yolox_m_8xb8-300e_humanart-c2c7a14a.onnx` | Apache-2.0 (MMPose/MMDet) | `https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/yolox_m_8xb8-300e_humanart-c2c7a14a.zip` | `3dea6513388889f0fff4b77bf7a26013600321b9eb9ceb0e9a400a82572f5f23` |

Descarga: bajar el zip, extraer `end2end.onnx` y `pipeline.json` y renombrarlos con el nombre del zip.
Matiz: los pesos se publican bajo Apache-2.0, pero se entrenaron con conjuntos (Body7: COCO, AI Challenger, CrowdPose,
MPII, Halpe…; Human-Art) que tienen sus propias condiciones; para un uso comercial conviene revisarlo con calma.
Dependencia: `onnxruntime` (MIT).

