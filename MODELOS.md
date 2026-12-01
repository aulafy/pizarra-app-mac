# Descargar los modelos de análisis · Download the analysis models

*Español abajo · English below*

---

## Español

> **Normalmente no hace falta leer esto:** la app los descarga sola con el botón **Descargar modelos**. Esta guía
> es para instalarlos a mano si la descarga automática no funciona (por ejemplo, sin internet en ese Mac).

Pizarra necesita unos modelos (los «cerebros» que reconocen jugadores, el campo y los equipos). Se descargan **una
sola vez**.

### Qué descargar

Desde la página **[Releases → modelos-v1](../../releases/tag/modelos-v1)** de este repositorio:

| Archivo | Tamaño | ¿Obligatorio? |
|---|---|---|
| `player_1024.mlpackage.zip` | 126 MB | **Sí** — reconoce jugadores y balón |
| `pitch_640.mlpackage.zip` | 130 MB | **Sí** — reconoce las líneas del campo |
| `siglip-base-patch16-224.zip` | 758 MB | Recomendado — separa los equipos (si no lo pones, se descarga solo en el primer análisis) |

Opcional, solo si quieres que Pizarra **lea los dorsales**: los dos trozos `qwen3-vl-4b-4bit.tar.partaa` y `…ab`
(2,9 GB en total). Para juntarlos y abrirlos, en el Terminal y dentro de la carpeta de descargas:
`cat qwen3-vl-4b-4bit.tar.part* | tar -xf -` (crea la carpeta `Qwen3-VL-4B-Instruct-4bit`).

Opcional, solo para el **análisis del movimiento (experimental)**: `movimiento.zip` (146 MB, modelos de pose RTMPose y
YOLOX de OpenMMLab, Apache-2.0). Se descarga desde la página «Movimiento» de un partido; a mano, descomprímelo dentro de
`models` (crea la carpeta `movimiento`).

### Dónde ponerlos, paso a paso

1. Abre el **Finder**, menú **Ir → Ir a la carpeta…** y escribe `~/Library/Application Support/Pizarra/app` (con la app instalada desde el .dmg).
2. Dentro, crea una carpeta llamada exactamente **`models`** (en minúsculas) si no existe.
3. Haz **doble clic en cada `.zip`** descargado: el Mac lo descomprime y aparece una carpeta.
4. **Arrastra cada carpeta resultante** dentro de `models`. Debe quedar así:

   ```
   ~/Library/Application Support/Pizarra/app/
     models/
       player_1024.mlpackage/
       pitch_640.mlpackage/
       siglip-base-patch16-224/
       Qwen3-VL-4B-Instruct-4bit/      ← solo si quieres leer dorsales
   ```

   Para el lector de dorsales: mueve la carpeta `Qwen3-VL-4B-Instruct-4bit` que creó el comando dentro de `models`.
5. Cierra y vuelve a abrir Pizarra. El aviso rojo desaparece si todo está en su sitio.

### Problemas habituales
- **Sigue el aviso:** revisa que la carpeta se llama `models` (no «Models» ni «modelos») y que dentro están las
  carpetas, no los `.zip`.
- **Una carpeta dentro de otra con el mismo nombre** (`player_1024.mlpackage/player_1024.mlpackage`): saca la de
  dentro y borra la vacía.
- **Comprobar que la descarga está entera (opcional):** en el Terminal, dentro de la carpeta de descargas:
  `shasum -a 256 -c SHA256SUMS.txt` (descarga también ese archivo).

Licencias y créditos de cada modelo: `docs/COMPONENTES.md` y el `README` que acompaña a los modelos en la Release.

---

## English

> **Usually you don't need this:** the app downloads them itself with the **Download models** button. This guide is
> for installing them manually if the automatic download doesn't work (e.g. that Mac has no internet).

Pizarra needs some models (the "brains" that recognise players, the pitch and teams). You download them **once**.

### What to download

From this repository's **[Releases → modelos-v1](../../releases/tag/modelos-v1)** page:

| File | Size | Required? |
|---|---|---|
| `player_1024.mlpackage.zip` | 126 MB | **Yes** — recognises players and the ball |
| `pitch_640.mlpackage.zip` | 130 MB | **Yes** — recognises the pitch lines |
| `siglip-base-patch16-224.zip` | 758 MB | Recommended — separates the teams (if missing, it downloads itself on the first analysis) |

Optional, only for **reading shirt numbers**: the two parts `qwen3-vl-4b-4bit.tar.partaa` and `…ab`
(2.9 GB in total). To join and unpack them, in Terminal inside the downloads folder:
`cat qwen3-vl-4b-4bit.tar.part* | tar -xf -` (creates the folder `Qwen3-VL-4B-Instruct-4bit`).

### Where to put them, step by step

1. Open **Finder**, menu **Go → Go to Folder…** and type `~/Library/Application Support/Pizarra/app` (with the app installed from the .dmg).
2. Inside it, create a folder named exactly **`models`** (lowercase) if it doesn't exist.
3. **Double-click each downloaded `.zip`**: your Mac unzips it into a folder.
4. **Drag each resulting folder** into `models`. It should look like this:

   ```
   ~/Library/Application Support/Pizarra/app/
     models/
       player_1024.mlpackage/
       pitch_640.mlpackage/
       siglip-base-patch16-224/
       Qwen3-VL-4B-Instruct-4bit/      ← only for shirt numbers
   ```

   For the shirt-number reader: move the `Qwen3-VL-4B-Instruct-4bit` folder the command created into `models`.
5. Close and reopen Pizarra. The red notice disappears when everything is in place.

### Common problems
- **The notice is still there:** check the folder is called `models` (not "Models") and contains the folders, not
  the `.zip` files.
- **A folder inside another with the same name** (`player_1024.mlpackage/player_1024.mlpackage`): move the inner one
  out and delete the empty one.
- **Check the download is complete (optional):** in Terminal, in the downloads folder:
  `shasum -a 256 -c SHA256SUMS.txt` (download that file too).

Licences and credits for each model: `docs/COMPONENTES.md` and the `README` that comes with the models in the Release.
