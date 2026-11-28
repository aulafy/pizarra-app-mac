# Cómo contribuir · How to contribute

*Español abajo · English below*

## Español

Hay cinco formas de ayudar. Cada una tiene sus reglas:

| Forma | Qué aportas | Acuerdo | Qué conservas | Qué recibes |
|---|---|---|---|---|
| **Informes de calidad** | números anónimos de un análisis (sin vídeo) | ninguno | todo | mejoras para tu tipo de cámara |
| **Correcciones y GPS** (desde la app) | respuestas de «Correcciones de 1 minuto» y el error medido con tu GPS (solo números) | ninguno | todo | cifras por jugador más fiables |
| **Issues** (errores, ideas) | descripción del problema | ninguno | todo | — |
| **Datos** (vídeos, fotogramas, marcas) | material para mejorar los modelos | [DATA_CONTRIBUTION.md](DATA_CONTRIBUTION.md) | la titularidad; puedes pedir que se borre | crédito en `CONTRIBUTORS.md` si quieres |
| **Código y documentación** | cambios por pull request | [CLA.md](CLA.md) | la autoría y el copyright | crédito en el historial y en `CONTRIBUTORS.md` |

### 1. Informes de calidad (lo que más ayuda)
*Si no programas, usa el botón de la app (punto 1b): es lo mismo.*

Analiza un partido tuyo y comparte el informe anónimo: tipo de cámara, resolución, tiempo, calidad de la
calibración, jugadores situados, cuántas «correcciones de 1 minuto» hiciste… **sin vídeo, sin nombres, sin lugares ni la fecha del partido** (sí el número de versión de Pizarra).

```bash
.venv/bin/python tools/bench_report.py <id del partido>
```

Pégalo en una issue (en GitHub: pestaña «Issues» → «New issue») con la plantilla «Resultado de benchmark». Revisa
antes que no identifique a nadie. El informe lleva también el modelo de Mac, el sistema y la versión de Pizarra.

### 1b. Desde la app, sin escribir nada
- **Menú del partido → «Enviar informe anónimo»:** los números del análisis, listos para enviar. Si la app no tiene
  configurado a dónde enviarlo, lo guarda en **Descargas**: mándalo a **learntouseai@gmail.com** (asunto «Pizarra
  feedback»).
- **Biblioteca → «Experimental: probar modelos con mis puntos marcados»:** si marcaste puntos en «Calibrar», la app
  compara los modelos con tus puntos en tu Mac y te ofrece enviar solo el resultado. Así elegimos qué modelo entra en
  la siguiente versión con pruebas de muchos clubes, sin recibir ninguna imagen.

### 1c. ¿Tu club usa GPS (chalecos, relojes)?
Es la ayuda más valiosa: nos dice cuánto se equivoca Pizarra en distancia y velocidad. Exporta la sesión de un
jugador en **GPX o TCX**. En la app: haz clic en el jugador → **Comparar con GPS** → elige el archivo y escribe la
hora a la que empezó la grabación → **Enviar el resultado (anónimo)**. Desde el código fuente también se puede:

```bash
.venv/bin/python tools/gps_compare.py <id del partido> <etiqueta o nombre del jugador> sesion.gpx --inicio 17:02:30 --out gps.json
```

Compara los mismos segundos y guarda solo el error (sin posiciones, nombres ni fechas). Envía `gps.json` como un
informe anónimo.
- Resultados de todos los clubes: un panel público de calidad que se genera con `tools/reports_dashboard.py` (aún no
  publicado; se enlazará aquí).

### 2. Issues
- **Error**: tipo de cámara y de campo, qué pasó y el mensaje que aparece.
- **Idea**: el problema del entrenador antes que la solución.
- No adjuntes vídeos ni capturas en las que se reconozca a jugadores.

### 3. Datos para entrenar
Los vídeos amateur son lo que más falta para mejorar Pizarra. Solo se aceptan si tienes derecho a cederlos y el
**permiso de quienes aparecen**. Las condiciones están en
[DATA_CONTRIBUTION.md](DATA_CONTRIBUTION.md): no publicamos tus vídeos, puedes pedir que se borren y solo se usan para
mejorar el análisis. Desde la app: menú del partido → **«Compartir para mejorar Pizarra…»** prepara un paquete (sin vídeo, con la cabeza de las personas detectadas difuminada; revísalo antes) que envías a **learntouseai@gmail.com**; **no los subas a las issues**.

### 4. Código
1. Abre o elige una issue y cuenta qué vas a hacer.
2. Fork y rama; cambios pequeños con un propósito claro.
3. Pruebas: `for t in tests/test_*.py; do .venv/bin/python $t; done`
4. Si afecta a resultados (calibración, detección, métricas), adjunta informes de calidad de antes y después.
5. Pull request con la plantilla, y la frase del CLA:
   > He leído el CLA y lo acepto para esta y mis futuras contribuciones a Pizarra.

**Por qué un CLA:** sigues siendo autor de tu código; el CLA nos permite distribuirlo también bajo otras licencias
(por ejemplo, para financiar el proyecto con una versión comercial) sin tener que pedir permiso a cada colaborador.

**Normas:** Python 3.12; sin dependencias nuevas si se puede, y nunca con licencias incompatibles con AGPL-3.0 (añade
cualquier dependencia nueva a `docs/COMPONENTES.md`); textos de la interfaz en español con su traducción en
`web/assets/i18n-en*.js`; mejor un hueco que un dato falso.

### Feedback
Escribe a **learntouseai@gmail.com** con el asunto **«Pizarra feedback»**.

### Conducta y aspectos legales
[CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) · [LEGAL.md](LEGAL.md) · [PRIVACY.md](PRIVACY.md)

---

## English

There are five ways to help, each with its own rules:

| Way | What you give | Agreement | What you keep | What you get |
|---|---|---|---|---|
| **Quality reports** | anonymous numbers from an analysis (no video) | none | everything | improvements for your camera type |
| **Corrections and GPS** (from the app) | "1-minute corrections" answers and the error measured with your GPS (numbers only) | none | everything | more reliable per-player figures |
| **Issues** (bugs, ideas) | a description | none | everything | — |
| **Data** (videos, frames, annotations) | material to improve the models | [DATA_CONTRIBUTION.md](DATA_CONTRIBUTION.md) | ownership; you can ask for deletion | credit in `CONTRIBUTORS.md` if you want |
| **Code and docs** | pull requests | [CLA.md](CLA.md) | authorship and copyright | credit in the history and `CONTRIBUTORS.md` |

### 1. Quality reports (most helpful)
*If you don't code, use the app's button (point 1b): it's the same.*

Analyse one of your matches and share the anonymous report: camera type, resolution, time, calibration quality,
players placed, how many "1-minute corrections" you made… **no video, no names, no places and no match date** (it does include the Pizarra version number): `.venv/bin/python tools/bench_report.py <match id>`.
Paste it into an issue (on GitHub: "Issues" tab → "New issue") using the "Benchmark result" template. Check first
that it doesn't identify anyone. The report also includes your Mac model, system and Pizarra version.

### 1b. From the app, without writing anything
- **Match menu → "Send anonymous report":** the analysis numbers, ready to send. If the app has no destination
  configured, it saves it in **Downloads**: send it to **learntouseai@gmail.com** (subject "Pizarra feedback").
- **Library → "Experimental: test models with my marked points":** if you marked points in "Calibrate", the app
  compares the models against your points on your Mac and offers to send only the result. That's how we choose which
  model goes into the next version with evidence from many clubs, without receiving any image.

### 1c. Does your club use GPS (vests, watches)?
This is the most valuable help: it tells us how wrong Pizarra is on distance and speed. Export a player's session as
**GPX or TCX**. In the app: click the player → **Compare with GPS** → choose the file and type the time the
recording started → **Send the result (anonymous)**. From the source code you can also run:

```bash
.venv/bin/python tools/gps_compare.py <match id> <player label or name> session.gpx --inicio 17:02:30 --out gps.json
```

It compares the same seconds and saves only the error (no positions, names or dates). Send `gps.json` as an
anonymous report.
- Results from all clubs: a public quality dashboard generated with `tools/reports_dashboard.py` (not published yet;
  it will be linked here).

### 2. Issues
- **Bug**: camera and pitch type, what happened and the message shown.
- **Idea**: the coach's problem before the solution.
- Don't attach videos or screenshots where players can be recognised.

### 3. Training data
Amateur videos are what Pizarra needs most. They're only accepted if you have the right to share them and the
**permission of the people who appear**. Terms in [DATA_CONTRIBUTION.md](DATA_CONTRIBUTION.md): we don't
publish your videos, you can ask for deletion, and they're only used to improve the analysis. From the app: match menu → **"Share to improve Pizarra…"** prepares an
package (no video, heads of detected people blurred; check it first) that you send to **learntouseai@gmail.com**; **don't upload them to issues**.

### 4. Code
1. Open or pick an issue and say what you'll do.
2. Fork and branch; small, focused changes.
3. Tests: `for t in tests/test_*.py; do .venv/bin/python $t; done`
4. If results change (calibration, detection, metrics), attach before/after quality reports.
5. Pull request with the template and the CLA sentence:
   > I have read the CLA and accept it for this and my future contributions to Pizarra.

**Why a CLA:** you remain the author of your code; the CLA lets us also distribute it under other licences (e.g. a
commercial version to fund the project) without asking every contributor.

**Rules:** Python 3.12; avoid new dependencies, never with AGPL-3.0-incompatible licences (add any new one to
`docs/COMPONENTES.md`); interface texts in Spanish with their translation in `web/assets/i18n-en*.js`; better a gap
than false data.

### Feedback
Write to **learntouseai@gmail.com** with the subject **"Pizarra feedback"**.

### Conduct and legal
[CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) · [LEGAL.md](LEGAL.md) · [PRIVACY.md](PRIVACY.md)
