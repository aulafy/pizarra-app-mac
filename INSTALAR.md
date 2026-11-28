# Instalar Pizarra · Install Pizarra

*Español abajo · English below*

---

## Español

> [!IMPORTANT]
> **Leer antes de instalar Pizarra en tu Mac**
>
> **Qué es.** Pizarra es parte de un **proyecto de investigación** que usa **modelos de inteligencia artificial de
> código abierto** para mejorar los datos que tienen el entrenador y los jugadores de cada partido de fútbol amateur.
> Es gratuita, se mejora continuamente y sus cifras son orientativas (las que aún están en pruebas salen marcadas
> «beta»: ver [Limitaciones](README.md#limitaciones)).
>
> **Por qué el Mac dirá que la app «no se ha podido verificar».** Esta versión **no está firmada ni verificada por
> Apple** (para eso hace falta una cuenta de desarrollador de pago, 99 € al año, y Pizarra es un proyecto personal y
> gratuito). Por eso macOS avisa la primera vez: solo te dice que Apple no la ha comprobado. Ese aviso no significa que
> la app esté dañada, pero tampoco es una garantía de seguridad: decides tú. Para ayudarte a decidir, **todo su código
> es público** en este repositorio y puedes revisarlo o compilarlo tú mismo.
>
> **Qué puedes hacer:**
> 1. **Permitirla en Ajustes:** menú Apple → Ajustes del Sistema → Privacidad y seguridad → **Abrir igualmente**
>    (paso a paso en [INSTALAR.md](#3-abrir-la-primera-vez)). Solo la primera vez.
> 2. **Compilar tu propio `.dmg`** en tu Mac a partir del código, sin descargar nada nuestro ya hecho:
>    [COMPILAR.md](COMPILAR.md).
> 3. **Mejorar y personalizar el código** con ayuda de **Claude Code** o **Codex** (en COMPILAR.md hay un texto listo
>    para pegar) y crear tu versión.
> 4. **No instalarla** si no te convence: puedes leer el código o esperar a una versión firmada.
>
> Pizarra se entrega «tal cual», sin garantía ([LEGAL.md](LEGAL.md)). Dudas y feedback: **learntouseai@gmail.com**
> (asunto «Pizarra feedback»).

**Necesitas:** un Mac con chip Apple (M1, M2, M3, M4 o posterior), macOS 13 o más reciente y unos 4 GB libres
(7 GB si quieres leer dorsales). No hace falta saber nada de informática.

### 1. Descargar
1. Entra en la página de **[descargas (Releases)](../../releases/latest)**.
2. Pulsa el archivo **`Pizarra.dmg`** para descargarlo (unos 600 MB). Enlace directo: [Pizarra.dmg](https://github.com/aulafy/pizarra-app-mac/releases/latest/download/Pizarra.dmg).

### 2. Instalar
1. Abre el archivo descargado (doble clic). Se abre una ventana con **Pizarra** y la carpeta **Aplicaciones**.
2. **Arrastra Pizarra encima de Aplicaciones.** Listo.

### 3. Abrir la primera vez
La app aún no está firmada por Apple, así que el Mac avisa la primera vez. Es normal:
1. Abre **Aplicaciones** en el Finder y haz **doble clic** en **Pizarra**.
2. Sale el aviso «No se ha podido verificar…». Pulsa **Hecho** (o **OK**). *No pulses «Trasladar a la Papelera».*
3. Abre el **menú Apple** (la manzana, arriba a la izquierda de la pantalla) → **Ajustes del Sistema → Privacidad y seguridad**. Baja hasta el final: verás
   «Se ha bloqueado "Pizarra"…». Pulsa **Abrir igualmente** y escribe la contraseña de tu Mac si te la pide.
4. Vuelve a abrir Pizarra y, en el último aviso, pulsa **Abrir igualmente**.

(En macOS 13 y 14 también vale: **clic derecho** sobre Pizarra → **Abrir** → **Abrir**.)

Solo hace falta la primera vez; después se abre con doble clic como cualquier app.

### 4. Descargar los modelos (un clic)
La primera vez, Pizarra muestra **«Falta un paso: descargar los modelos de análisis»**. Pulsa **Descargar modelos**
(1 GB, una sola vez; se ve el progreso). Cuando termina, ya puedes **Subir partido**. Si subes un partido sin
haberlos descargado, Pizarra los descarga sola antes de analizar.

¿Quieres que lea los **dorsales**? La primera vez que pulses **Leer dorsales** (menú «…» de un partido), te ofrecerá
descargar el lector (2,9 GB, una sola vez).

### Si algo no va
- **«No se pudo descargar»:** comprueba la conexión a internet y vuelve a pulsar el botón; lo que ya se había descargado entero no se vuelve a bajar.
- **No arranca:** escribe a **learntouseai@gmail.com** contando qué Mac tienes y qué ves. El registro está en
  `~/Library/Logs/Pizarra/`.
- **Desinstalar:** arrastra Pizarra de Aplicaciones a la Papelera. Tus partidos y los modelos están en
  `~/Library/Application Support/Pizarra` (bórrala si también quieres eliminarlos).

Pizarra se entrega «tal cual», sin garantía: [LEGAL.md](LEGAL.md).

---

## English

> [!IMPORTANT]
> **Read before installing Pizarra on your Mac**
>
> **What it is.** Pizarra is part of a **research project** that uses **open-source AI models** to improve the data
> available to the coach and players of every amateur football match. It's free, it's improved continuously and its
> figures are indicative (those still being tested are marked "beta": see [Limitations](README.md#limitations)).
>
> **Why your Mac will say the app "could not be verified".** This version **is not signed or verified by Apple** (that
> needs a paid developer account, €99 a year, and Pizarra is a free personal project). So macOS warns you the first
> time: it only tells you Apple hasn't checked it. The warning doesn't mean the app is damaged, but it isn't a safety
> guarantee either: it's your decision. To help you decide, **all its code is public** in this repository and you can
> review it or build it yourself.
>
> **What you can do:**
> 1. **Allow it in Settings:** Apple menu → System Settings → Privacy & Security → **Open Anyway** (step by step in
>    [INSTALAR.md](#3-open-it-the-first-time)). Only the first time.
> 2. **Build your own `.dmg`** on your Mac from the code, without downloading anything pre-built from us:
>    [COMPILAR.md](COMPILAR.md).
> 3. **Improve and customise the code** with help from **Claude Code** or **Codex** (COMPILAR.md has a ready-made prompt
>    to paste) and create your own version.
> 4. **Don't install it** if you're not convinced: you can read the code or wait for a signed version.
>
> Pizarra is provided "as is", without warranty ([LEGAL.md](LEGAL.md)). Questions and feedback:
> **learntouseai@gmail.com** (subject "Pizarra feedback").

**You need:** a Mac with Apple silicon (M1, M2, M3, M4 or later), macOS 13 or newer and about 4 GB free (7 GB if
you want shirt-number reading). No technical knowledge needed.

### 1. Download
1. Go to the **[downloads (Releases)](../../releases/latest)** page.
2. Click the **`Pizarra.dmg`** file to download it (about 600 MB). Direct link: [Pizarra.dmg](https://github.com/aulafy/pizarra-app-mac/releases/latest/download/Pizarra.dmg).

### 2. Install
1. Open the downloaded file (double-click). A window opens with **Pizarra** and the **Applications** folder
   (shown as "Aplicaciones").
2. **Drag Pizarra onto Applications.** Done.

### 3. Open it the first time
The app isn't signed by Apple yet, so your Mac warns you the first time. That's normal:
1. Open **Applications** in Finder and **double-click** **Pizarra**.
2. A warning says it "could not be verified". Click **Done** (or **OK**). *Don't click "Move to Trash".*
3. Open the **Apple menu** (the apple at the top left of the screen) → **System Settings → Privacy & Security**. Scroll to the bottom: you'll see
   ""Pizarra" was blocked…". Click **Open Anyway** and type your Mac password if asked.
4. Open Pizarra again and, in the last warning, click **Open Anyway**.

(On macOS 13 and 14 this also works: **right-click** Pizarra → **Open** → **Open**.)

Only the first time; after that it opens with a double-click like any app.

### 4. Download the models (one click)
The first time, Pizarra shows **"One step left: download the analysis models"**. Click **Download models** (1 GB,
only once; progress is shown). When it finishes, you can **Upload match**. If you upload a match before
downloading them, Pizarra downloads them itself before analysing.

Want it to read **shirt numbers**? The first time you click **Read shirt numbers** (a match's "…" menu), it offers to
download the reader (2.9 GB, only once).

### If something goes wrong
- **"Couldn't download":** check your internet connection and click the button again; files already fully downloaded aren't downloaded again.
- **It won't start:** write to **learntouseai@gmail.com** saying which Mac you have and what you see. The log is in
  `~/Library/Logs/Pizarra/`.
- **Uninstall:** drag Pizarra from Applications to the Bin. Your matches and the models are in
  `~/Library/Application Support/Pizarra` (delete it too if you want them gone).

Pizarra is provided "as is", without warranty: [LEGAL.md](LEGAL.md).
