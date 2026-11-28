# Compilar tu propia Pizarra · Build your own Pizarra

*Español abajo · English below*

---

## Español

Pizarra es software libre (AGPL-3.0): puedes compilar el código en tu Mac y crear **tu propia app**, con tus cambios
(textos, colores, el contacto de tu club, nuevas funciones…). Si distribuyes una versión modificada, la AGPL te pide
publicar también su código.

### Qué necesitas
- Mac con chip Apple (M1 o posterior), macOS 13 o más reciente, unos 15 GB libres.
- Conexión a internet la primera vez.
- No hace falta Homebrew ni instalar Python a mano: el script lo prepara todo.

### Pasos
1. **Herramientas de Apple** (una vez). En el Terminal:
   ```bash
   xcode-select --install
   ```
2. **Descarga el código:**
   ```bash
   git clone https://github.com/aulafy/pizarra-app-mac.git
   cd pizarra-app-mac
   ```
3. **Prepara el entorno** (Python 3.12, librerías y modelos; 15–30 minutos la primera vez):
   ```bash
   desktop/install.sh
   ```
   Qué hace fuera de la carpeta del proyecto: instala `uv` (en `~/.local/bin`) y Python 3.12 si no están, y crea o
   **sustituye** una app de pruebas en `~/Applications/Pizarra.app`. Tus partidos no se tocan.

   Para ir más rápido, antes de ejecutarlo descarga de las Releases (`modelos-v1`) `player_1024.mlpackage.zip` y
   `pitch_640.mlpackage.zip`, descomprímelos y deja las dos carpetas en **`models/` dentro de la carpeta del
   proyecto** (`pizarra-app-mac/models/`). Así no se descargan los pesos originales ni se convierten. Ojo: no es la
   carpeta de la app instalada que explica MODELOS.md.
4. **Haz tus cambios** (opcional): por ejemplo, el correo de contacto en `edition.json` (`"contact": "…"`), los textos
   de la interfaz en `web/` (con su traducción en `web/assets/i18n-en*.js`) o el análisis en `analytics/`.
5. **Prueba tus cambios** sin crear la app:
   ```bash
   .venv/bin/python serve.py 8795
   ```
   y abre `http://127.0.0.1:8795` en el navegador.
6. **Crea la app y el instalador:**
   ```bash
   .venv/bin/python desktop/build_bundle.py
   ```
   Resultado: `dist/Pizarra.app` y `dist/Pizarra.dmg`. Entra todo lo que esté en la carpeta (también tus
   archivos nuevos), salvo lo que ignora `.gitignore`. Los modelos **no** van dentro: la app los descarga la primera
   vez. Arrastra la app a Aplicaciones. Como no está firmada por
   Apple, la primera vez hay que permitirla en Ajustes ([INSTALAR.md](INSTALAR.md)).

### Pedir ayuda a un asistente de programación
Si usas **Claude Code** o **Codex**, abre el asistente dentro de la carpeta `pizarra-app-mac` y pégale esto:

```text
Quiero compilar Pizarra (este repositorio) en mi Mac y crear mi propia app. Lee README.md, COMPILAR.md e INSTALAR.md.
Después, paso a paso y explicándome cada comando antes de ejecutarlo:
1) comprueba que mi Mac tiene chip Apple, macOS 13 o más reciente, espacio libre suficiente y las herramientas de
   Apple (xcode-select);
2) ejecuta desktop/install.sh (avísame antes: instala uv y Python si faltan y crea o sustituye
   ~/Applications/Pizarra.app) y resuelve los errores que salgan;
3) arranca .venv/bin/python serve.py 8795 y comprueba que la página http://127.0.0.1:8795 abre;
4) [opcional: describe aquí tus cambios, p. ej. «pon el correo de mi club en edition.json» o «cambia el color
   principal»] y pruébalos;
5) crea la app con .venv/bin/python desktop/build_bundle.py y dime dónde quedan la app y el .dmg.
Aparte de lo que hace desktop/install.sh, no subas nada a internet ni cambies nada fuera de esta carpeta sin
preguntarme.
```

### Feedback
Escribe a **learntouseai@gmail.com** con el asunto **«Pizarra feedback»**.

---

## English

Pizarra is free software (AGPL-3.0): you can build the code on your Mac and create **your own app**, with your
changes (texts, colours, your club's contact, new features…). If you distribute a modified version, the AGPL requires
you to publish its code too.

### What you need
- Mac with Apple silicon (M1 or later), macOS 13 or newer, about 15 GB free.
- Internet the first time.
- No Homebrew and no manual Python install needed: the script sets everything up.

### Steps
1. **Apple's tools** (once). In Terminal:
   ```bash
   xcode-select --install
   ```
2. **Get the code:**
   ```bash
   git clone https://github.com/aulafy/pizarra-app-mac.git
   cd pizarra-app-mac
   ```
3. **Set up the environment** (Python 3.12, libraries and models; 15–30 minutes the first time):
   ```bash
   desktop/install.sh
   ```
   What it does outside the project folder: installs `uv` (in `~/.local/bin`) and Python 3.12 if missing, and creates
   or **replaces** a test app in `~/Applications/Pizarra.app`. Your matches aren't touched.

   To go faster, before running it download `player_1024.mlpackage.zip` and `pitch_640.mlpackage.zip` from the
   Releases (`modelos-v1`), unzip them and put both folders in **`models/` inside the project folder**
   (`pizarra-app-mac/models/`). Then the original weights are neither downloaded nor converted. Note: this is not the
   installed app's folder described in MODELOS.md.
4. **Make your changes** (optional): for example the contact email in `edition.json` (`"contact": "…"`), the interface
   texts in `web/` (with their translation in `web/assets/i18n-en*.js`) or the analysis in `analytics/`.
5. **Try your changes** without building the app:
   ```bash
   .venv/bin/python serve.py 8795
   ```
   and open `http://127.0.0.1:8795` in your browser.
6. **Build the app and the installer:**
   ```bash
   .venv/bin/python desktop/build_bundle.py
   ```
   Result: `dist/Pizarra.app` and `dist/Pizarra.dmg`. Everything in the folder goes in (including your new
   files), except what `.gitignore` ignores. The models do **not** go inside: the app downloads them the first time.
   Drag the app to Applications. As it isn't signed by Apple,
   the first time you have to allow it in Settings ([INSTALAR.md](INSTALAR.md)).

### Ask a coding assistant for help
If you use **Claude Code** or **Codex**, open the assistant inside the `pizarra-app-mac` folder and paste this:

```text
I want to build Pizarra (this repository) on my Mac and create my own app. Read README.md, COMPILAR.md and
INSTALAR.md. Then, step by step and explaining each command before running it:
1) check that my Mac has Apple silicon, macOS 13 or newer, enough free space and Apple's tools (xcode-select);
2) run desktop/install.sh (tell me first: it installs uv and Python if missing and creates or replaces
   ~/Applications/Pizarra.app) and fix any errors that come up;
3) start .venv/bin/python serve.py 8795 and check that http://127.0.0.1:8795 opens;
4) [optional: describe your changes here, e.g. "put my club's email in edition.json" or "change the main colour"]
   and test them;
5) build the app with .venv/bin/python desktop/build_bundle.py and tell me where the app and the .dmg are.
Apart from what desktop/install.sh does, don't upload anything to the internet or change anything outside this
folder without asking me.
```

### Feedback
Write to **learntouseai@gmail.com** with the subject **"Pizarra feedback"**.
