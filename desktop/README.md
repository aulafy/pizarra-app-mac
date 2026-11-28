# Pizarra para Mac (app de escritorio)

Pizarra en su propia ventana, sin navegador. Todo se queda en el ordenador: vídeos, análisis e informes no se suben
a ningún sitio.

## Requisitos

- Mac con chip Apple (M1 o posterior), macOS 13 o más reciente. Recomendado 16 GB de memoria o más.
- [Homebrew](https://brew.sh) y `brew install ffmpeg`.
- Unos 4 GB libres (unos 6 GB más si se instala la lectura de dorsales), más el espacio de los vídeos.

## Instalar

```bash
cd carpeta/del/proyecto
desktop/install.sh            # antes, pon los modelos en models/ (MODELOS.md); --dorsales para leer números (~6 GB)
```

Crea `~/Applications/Pizarra.app`. Ábrela desde ahí o con Spotlight («Pizarra»).

## Cómo funciona

- Al abrir, arranca el servidor local de Pizarra (o usa el que ya esté en marcha) y lo muestra en una ventana.
- Al cerrar la ventana se para el servidor, salvo que haya un partido analizándose o leyendo dorsales: entonces
  sigue en segundo plano hasta terminar.
- Registro del servidor: `~/Library/Logs/Pizarra/servidor.log`.
- El informe en PDF se guarda en Descargas y se enseña en el Finder; los enlaces de fuera se abren en el navegador.
- La app usa esta carpeta del proyecto. Si la mueves, vuelve a crearla con `desktop/build_app.sh`.

## Prueba automática

```bash
PIZARRA_PORT=8899 PIZARRA_SELFTEST=/tmp/prueba.json .venv/bin/python desktop/pizarra_app.py
```

Abre la app en un puerto libre y, dentro de su ventana, comprueba la biblioteca, un partido (datos, vídeo y
recuadros), el informe, el botón de PDF (guarda en Descargas y lo borra) y que un enlace de fuera se abre en el
navegador del sistema; al cerrar, que el servidor se para. Deja el resultado en el JSON.

## Tiempos orientativos (MacBook Air M4, 24 GB)

Un partido de 10 minutos en 1080p tarda entre 45 y 60 minutos en analizarse; uno de 90 minutos, varias horas.
Se puede seguir usando el Mac mientras tanto.

## Pendiente

- App autocontenida (sin carpeta del proyecto) y firmada por Apple, para instalar con doble clic.
