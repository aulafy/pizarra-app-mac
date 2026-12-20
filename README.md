<p align="center"><img src="assets/pizarra.svg" width="560" alt="Pizarra · Football match analysis"></p>

> **Pizarra is under continuous development.** Estimates may change between versions. [Coach’s quick guide](QUICKSTART.md)

# Pizarra para Mac · Pizarra for Mac

*Español abajo · English below*

---

## Español

> [!IMPORTANT]
> **Leer antes de instalar Pizarra en tu Mac**
>
> **Qué es.** Pizarra es parte de un **proyecto de investigación** que usa **modelos de inteligencia artificial de
> código abierto** para mejorar los datos que tienen el entrenador y los jugadores de cada partido de fútbol amateur.
> Es gratuita, se mejora continuamente y sus cifras son orientativas (las que aún están en pruebas salen marcadas
> «beta»: ver [Limitaciones](#limitaciones)).
>
> **Por qué el Mac dirá que la app «no se ha podido verificar».** Esta versión **no está firmada ni verificada por
> Apple** (para eso hace falta una cuenta de desarrollador de pago, 99 € al año, y Pizarra es un proyecto personal y
> gratuito). Por eso macOS avisa la primera vez: solo te dice que Apple no la ha comprobado. Ese aviso no significa que
> la app esté dañada, pero tampoco es una garantía de seguridad: decides tú. Para ayudarte a decidir, **todo su código
> es público** en este repositorio y puedes revisarlo o compilarlo tú mismo.
>
> **Qué puedes hacer:**
> 1. **Permitirla en Ajustes:** menú Apple → Ajustes del Sistema → Privacidad y seguridad → **Abrir igualmente**
>    (paso a paso en [INSTALAR.md](INSTALAR.md)). Solo la primera vez.
> 2. **Compilar tu propio `.dmg`** en tu Mac a partir del código, sin descargar nada nuestro ya hecho:
>    [COMPILAR.md](COMPILAR.md).
> 3. **Mejorar y personalizar el código** con ayuda de **Claude Code** o **Codex** (en COMPILAR.md hay un texto listo
>    para pegar) y crear tu versión.
> 4. **No instalarla** si no te convence: puedes leer el código o esperar a una versión firmada.
>
> Pizarra se entrega «tal cual», sin garantía ([LEGAL.md](LEGAL.md)). Dudas y feedback: **learntouseai@gmail.com**
> (asunto «Pizarra feedback»).

> **Pizarra se mejora continuamente.** Versión actual: **0.9.4** · qué cambia en cada versión: [CHANGELOG.md](CHANGELOG.md)
> · descargas en [Releases](../../releases/latest). Feedback:
> **learntouseai@gmail.com** (asunto «Pizarra feedback»).

**Pizarra** analiza vídeos de partidos de fútbol en tu Mac: sitúa a los jugadores en el campo, sigue el balón, mide
posesión, forma del equipo y físico, puede leer dorsales y prepara un informe en PDF para el entrenador. **Todo se
queda en tu ordenador**: los vídeos no se suben a ningún sitio y la app no envía nada si tú no pulsas un botón para
hacerlo.

Es **software libre y gratuito, en desarrollo**. Antes de usarlo, lee [qué hace bien y qué no](#limitaciones).

### Requisitos
- Mac con chip Apple (M1, M2, M3, M4 o posterior). No funciona en Mac con procesador Intel.
- macOS 13 (Ventura) o más reciente.
- 16 GB de memoria recomendados.
- Unos 4 GB libres para la app y los modelos (unos 7 GB con la lectura de dorsales) y espacio para tus vídeos.
- Conexión a internet para descargar la app y los modelos la primera vez (y, si quieres, para enviar informes o fotogramas; la app
  no envía nada por su cuenta).

### Instalación (3 pasos, sin saber informática)
1. Descarga **[Pizarra.dmg](https://github.com/aulafy/pizarra-app-mac/releases/latest/download/Pizarra.dmg)** (unos 600 MB; siempre la última versión, también en [Releases](../../releases/latest)).
2. Ábrelo y **arrastra Pizarra a Aplicaciones**. La primera vez el Mac avisa (aún no está firmada por Apple): **Ajustes del Sistema → Privacidad y seguridad → Abrir igualmente** ([paso a paso](INSTALAR.md)).
3. En la app, pulsa **Descargar modelos** (1 GB, una sola vez).

Paso a paso con todos los detalles: **[INSTALAR.md](INSTALAR.md)**. Todo va dentro de la app: no hace falta
instalar Python, Homebrew ni nada más.

### Primeros pasos
1. Pulsa **Subir partido** y elige el vídeo. Lee antes «Cómo grabar para que el análisis salga bien».
2. Espera al análisis: un partido de 10 minutos tarda entre 45 y 60 minutos. Puedes seguir usando el Mac.
3. Pulsa **Abrir análisis** para ver el vídeo con los jugadores marcados e **Informe** para el PDF.

### Cómo grabar
Cámara alta y quieta (trípode o mástil de 5–6 m) en la banda, a la altura del centro del campo; que se vean las
líneas; plano abierto y poco zoom; móvil en horizontal, 1080p.

### Limitaciones
Pizarra es útil hoy para **ver el partido con los jugadores marcados, la posesión, la forma del equipo y los momentos
a revisar**. Las cifras por jugador aún no son fiables con una sola cámara amateur. Lo que debes saber (los
porcentajes son orientativos: medidos en nuestras pruebas con 8 partidos de distintas cámaras; en tu vídeo pueden ser
otros, y cada análisis te dice los suyos):
- **Cada cifra dice cuánto fiarse:** las marcadas **«beta»** están en pruebas, sin error medido. Hoy lo son todas las
  de cada jugador (distancia, velocidad, sprints, pases) y las de equipo cuando el campo se reconoce en menos de la
  mitad del vídeo.
- **Solo hay datos donde se ven las líneas del campo.** Según la cámara, entre el 25 % y el 80 % del vídeo. El resto
  no cuenta; la app avisa y puedes mejorarlo marcando unos puntos en «Calibrar».
- **Un mismo jugador puede salir partido en varios tramos** (de 8 a 18 en cámaras amateur) cuando se tapa o sale de
  plano. Con las **«Correcciones de 1 minuto»** (pestaña Jugadores) confirmas quién es quién y la app junta esos
  tramos.
- **Dorsales:** se leen solo cuando se ven claros; los dudosos salen con «¿#6?».
- **El balón** se pierde a menudo (pequeño, tapado o en el aire): se localiza en el 35–45 % de los fotogramas y el
  resto se interpola.
- **Cámaras que funcionan peor:** muy bajas, a mano, con mucho zoom o con césped donde no se ven las líneas.
- **Retransmisiones de TV:** funcionan, pero los cambios de plano y repeticiones cortan los datos.
- **Lento:** un partido de 10 minutos tarda 45–60 minutos en un MacBook Air M4.
- **Solo Mac con chip Apple.** No hay versión para Windows, móvil ni web.
- **No está firmada por Apple:** la primera vez hay que permitirla en Ajustes ([INSTALAR.md](INSTALAR.md)).

El plan para hacer fiables las cifras por jugador (comparación con GPS, correcciones de los clubes) está en marcha:
[cómo ayudar](#cómo-ayudar).

### Cómo ayudar
Sin saber programar, desde la app:
- **«Enviar informe anónimo»** (menú «…» de un partido): solo números sobre cómo ha ido el análisis.
- **«Correcciones de 1 minuto»** (pestaña Jugadores): cada respuesta enseña a Pizarra dónde se equivoca.
- **«Comparar con GPS»** (al hacer clic en un jugador), si tu club usa chalecos o relojes: mide el error real de
  distancia y velocidad. Es la ayuda más valiosa.
- **«Experimental: probar modelos con mis puntos marcados»** (biblioteca): compara modelos en tu Mac y envía el
  resultado.
- **«Compartir para mejorar Pizarra»** (menú «…»): fotogramas con las cabezas difuminadas para reentrenar, con permiso (revísalos antes de enviarlos).

Con código, traducciones o avisando de fallos: [CONTRIBUTING.md](CONTRIBUTING.md). Compilar tu propia versión: [COMPILAR.md](COMPILAR.md).

### Aviso legal y licencia
- **El software se entrega «tal cual», sin garantía**, y no nos hacemos responsables de fallos de instalación, de uso
  ni de sus consecuencias: [LEGAL.md](LEGAL.md). Los datos son estimaciones: no los uses para decisiones médicas.
- Eres responsable de tener permiso para grabar y analizar tus vídeos y de cumplir la normativa que les aplique.
- Licencia: AGPL-3.0 ([LICENSE](LICENSE)). Componentes y modelos de terceros, licencias, tamaños y descargas:
  [docs/COMPONENTES.md](docs/COMPONENTES.md).
- Privacidad: [PRIVACY.md](PRIVACY.md) · Contribuir: [CONTRIBUTING.md](CONTRIBUTING.md) (código: [CLA.md](CLA.md);
  vídeos y datos: [DATA_CONTRIBUTION.md](DATA_CONTRIBUTION.md)).

### Autor y contacto
**aulafy.net** · learntouseai@gmail.com (feedback: asunto «Pizarra feedback»)

---

## English

> [!IMPORTANT]
> **Read before installing Pizarra on your Mac**
>
> **What it is.** Pizarra is part of a **research project** that uses **open-source AI models** to improve the data
> available to the coach and players of every amateur football match. It's free, it's improved continuously and its
> figures are indicative (those still being tested are marked "beta": see [Limitations](#limitations)).
>
> **Why your Mac will say the app "could not be verified".** This version **is not signed or verified by Apple** (that
> needs a paid developer account, €99 a year, and Pizarra is a free personal project). So macOS warns you the first
> time: it only tells you Apple hasn't checked it. The warning doesn't mean the app is damaged, but it isn't a safety
> guarantee either: it's your decision. To help you decide, **all its code is public** in this repository and you can
> review it or build it yourself.
>
> **What you can do:**
> 1. **Allow it in Settings:** Apple menu → System Settings → Privacy & Security → **Open Anyway** (step by step in
>    [INSTALAR.md](INSTALAR.md)). Only the first time.
> 2. **Build your own `.dmg`** on your Mac from the code, without downloading anything pre-built from us:
>    [COMPILAR.md](COMPILAR.md).
> 3. **Improve and customise the code** with help from **Claude Code** or **Codex** (COMPILAR.md has a ready-made prompt
>    to paste) and create your own version.
> 4. **Don't install it** if you're not convinced: you can read the code or wait for a signed version.
>
> Pizarra is provided "as is", without warranty ([LEGAL.md](LEGAL.md)). Questions and feedback:
> **learntouseai@gmail.com** (subject "Pizarra feedback").

> **Pizarra is improved continuously.** Current version: **0.9.4** · what changes in each version:
> [CHANGELOG.md](CHANGELOG.md) · downloads in [Releases](../../releases/latest). Feedback:
> **learntouseai@gmail.com** (subject "Pizarra feedback").

**Pizarra** analyses football match videos on your Mac: it places players on the pitch, tracks the ball, measures
possession, team shape and physical output, can read shirt numbers and prepares a PDF report for the coach.
**Everything stays on your computer**: videos are never uploaded and the app sends nothing unless you click a button
to do so.

It's **free, open-source software, in development**. Before using it, read [what it does well and what it
doesn't](#limitations).

### Requirements
- Mac with Apple silicon (M1, M2, M3, M4 or later). Intel Macs are not supported.
- macOS 13 (Ventura) or newer.
- 16 GB of memory recommended.
- About 4 GB free for the app and models (about 7 GB with shirt-number reading) plus space for your videos.
- Internet to download the app and the models the first time (and, if you want, to send reports or frames; the app sends
  nothing on its own).

### Installation (3 steps, no technical knowledge needed)
1. Download **[Pizarra.dmg](https://github.com/aulafy/pizarra-app-mac/releases/latest/download/Pizarra.dmg)** (about 600 MB; always the latest version, also in [Releases](../../releases/latest)).
2. Open it and **drag Pizarra to Applications**. The first time your Mac warns you (not yet signed by Apple): **System Settings → Privacy & Security → Open Anyway** ([step by step](INSTALAR.md)).
3. In the app, click **Download models** (1 GB, only once).

Step by step with every detail: **[INSTALAR.md](INSTALAR.md)**. Everything is inside the app: no need to install
Python, Homebrew or anything else.

### Getting started
1. Click **Upload match** and choose the video. First read the recording tips in that window.
2. Wait for the analysis: a 10-minute match takes 45–60 minutes. You can keep using your Mac.
3. Click **Open analysis** to watch the video with players marked, and **Report** for the PDF.

### How to record
High, steady camera (tripod or 5–6 m mast) on the touchline, level with the halfway line; pitch lines visible;
wide shot with little zoom; phone in landscape, 1080p.

### Limitations
Today Pizarra is useful for **watching the match with players marked, possession, team shape and moments to
review**. Per-player figures aren't reliable yet with a single amateur camera. What you should know (the
percentages are indicative: measured in our tests with 8 matches from different cameras; your video may differ, and
each analysis tells you its own):
- **Every figure says how far to trust it:** those marked **"beta"** are being tested, with no measured error. Today
  that's every per-player figure (distance, speed, sprints, passes) and team figures when the pitch is recognised in
  less than half of the video.
- **There's only data where the pitch lines are visible.** Depending on the camera, 25 %–80 % of the video. The rest
  doesn't count; the app warns you and you can improve it by marking a few points in "Calibrate".
- **The same player can be split into several segments** (8 to 18 with amateur cameras) when hidden or out of shot.
  With **"1-minute corrections"** (Players tab) you confirm who's who and the app joins those segments.
- **Shirt numbers** are read only when clearly visible; uncertain ones show as "#6?".
- **The ball** is often lost (small, hidden or in the air): it's located in 35–45 % of frames and the rest is
  interpolated.
- **Cameras that work worse:** very low, handheld, heavily zoomed, or grass where the lines can't be seen.
- **TV broadcasts:** they work, but camera cuts and replays interrupt the data.
- **Slow:** a 10-minute match takes 45–60 minutes on a MacBook Air M4.
- **Apple-silicon Macs only.** No Windows, mobile or web version.
- **Not signed by Apple:** the first time you have to allow it in Settings ([INSTALAR.md](INSTALAR.md)).

The plan to make per-player figures reliable (GPS comparison, corrections from clubs) is under way:
[how to help](#how-to-help).

### How to help
No coding needed, from the app:
- **"Send anonymous report"** (a match's "…" menu): just numbers about how the analysis went.
- **"1-minute corrections"** (Players tab): every answer shows Pizarra where it goes wrong.
- **"Compare with GPS"** (click a player), if your club uses vests or watches: measures the real distance and speed
  error. It's the most valuable help.
- **"Experimental: test models with my marked points"** (library): compares models on your Mac and sends the result.
- **"Share to improve Pizarra"** ("…" menu): frames with heads blurred for retraining, with permission (check them before sending).

With code, translations or bug reports: [CONTRIBUTING.md](CONTRIBUTING.md). Build your own version: [COMPILAR.md](COMPILAR.md).

### Legal notice and licence
- **The software is provided "as is", without warranty**, and we accept no liability for installation or usage
  failures or their consequences: [LEGAL.md](LEGAL.md). The data are estimates: don't use them for medical decisions.
- You are responsible for having permission to record and analyse your videos and for complying with the law that applies to them.
- Licence: AGPL-3.0 ([LICENSE](LICENSE)). Third-party components and models, licences, sizes and downloads:
  [docs/COMPONENTES.md](docs/COMPONENTES.md).
- Privacy: [PRIVACY.md](PRIVACY.md) · Contributing: [CONTRIBUTING.md](CONTRIBUTING.md) (code: [CLA.md](CLA.md);
  videos and data: [DATA_CONTRIBUTION.md](DATA_CONTRIBUTION.md)).

### Author and contact
**aulafy.net** · learntouseai@gmail.com (feedback: subject "Pizarra feedback")
