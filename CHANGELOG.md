# Novedades · What's new

*Español abajo · English below*

Cómo se numeran las versiones: **mayor.menor.corrección** (por ejemplo, 0.9.0).
- **mayor** (0 → 1): cambios grandes; la 1.0 llegará cuando las cifras por jugador tengan su error medido.
- **menor** (0.9 → 0.10): funciones nuevas o modelos nuevos.
- **corrección** (0.9.0 → 0.9.1): arreglos sin funciones nuevas.

Cada versión se publica en [Releases](../../releases) con su `Pizarra.dmg`. La app enseña su versión al pie de la
biblioteca, con un enlace a esta página.

*Versions are numbered **major.minor.patch** (e.g. 0.9.0): **major** for big changes (1.0 will come when per-player
figures have a measured error), **minor** for new features or models, **patch** for fixes. Each version is published
in [Releases](../../releases) with its `Pizarra.dmg`; the app shows its version at the bottom of the library, linking
here.*

---

## Español

### 0.9.4 · 28-11-2026 · exportaciones estándar
- **Tracking en formato Metrica** (pestaña «Datos y exportar»): posiciones de jugadores y balón a 25 fps, que se abren
  con kloppy, codeball, socceraction y otras librerías de análisis.
- **Cortes de vídeo en XML de Sportscode**: momentos tácticos, fases, tiros y goles como cortes etiquetados, que se
  importan en Sportscode/Hudl, Nacsport o LongoMatch junto al vídeo.
- **Arreglo:** en la app de Mac, las exportaciones CSV y JSON no se guardaban; ahora van a Descargas.

### 0.9.3 · 28-11-2026 · dorsales automáticos
- **Los dorsales se leen solos al terminar el análisis**, si tienes el lector instalado (botón «Leer dorsales» la
  primera vez). Mientras lee, el partido ya se puede abrir. Para desactivarlo: variable `PIZARRA_AUTO_NUMBERS=0`.

### 0.9.2 · 28-11-2026 · traducción
- En inglés, la tabla de jugadores ya no muestra palabras en español («tramos», «min medidos»).

### 0.9.1 · 28-11-2026 · seguridad
- **Seguridad:** el servidor local de Pizarra solo acepta peticiones dirigidas a tu propio Mac y, las que cambian algo,
  solo desde la propia app. Protege tus partidos frente a páginas web malintencionadas abiertas a la vez en el
  navegador (técnica llamada *DNS rebinding*). Recomendado actualizar.
- **Correcciones de 1 minuto:** Pizarra enseña primero las parejas más claras y da su opinión («cree que sí / que no /
  no está segura»), calculada con el parecido de los dos recortes. Decide siempre el entrenador.

### 0.9.0 · 28-11-2026 · primera versión pública (beta, proyecto de investigación)
**Instalación**
- App de Mac autocontenida: no hace falta instalar Python ni nada más. Se descarga como `Pizarra.dmg`, con enlace
  directo a la última versión.
- Los modelos se descargan con un botón (1 GB). Si subes un partido sin haberlos descargado, Pizarra los descarga sola.
- Mensajes de error sin jerga (sin internet, disco lleno, archivo dañado).
- Recuadro «Leer antes de instalar»: qué es Pizarra y por qué macOS avisa la primera vez.

**Análisis**
- Seguimiento con compensación del movimiento de la cámara, detección en mosaico y unión de tramos para cámaras
  amateur (trípode, mástil, Veo, Reeplayer…).
- **Lector de dorsales nuevo: Qwen3-VL-4B.** Lee igual que el anterior en nuestras pruebas, 2,5 veces más rápido y
  con la mitad de descarga (2,9 GB en vez de 5,7).

**Fiabilidad**
- Etiqueta **«beta»** junto a cada cifra que aún no tiene su error medido, con la explicación al pasar el ratón.
- **Correcciones de 1 minuto:** la app pregunta «¿es el mismo jugador?» con dos recortes y un marco amarillo; cada
  «sí» junta sus tramos.
- **Comparar con GPS:** si tu club usa chalecos o relojes (GPX o TCX), mide el error real de distancia y velocidad.

**Ayudar a mejorar Pizarra (siempre voluntario)**
- Informe anónimo (solo números), prueba de modelos con tus puntos marcados y comparación con GPS.
- Paquete de fotogramas con las cabezas difuminadas para reentrenar, con acuerdo de aportación de datos.

**Documentación**
- Español e inglés en la app y en la guía inicial de cada página.
- Limitaciones explicadas, cómo contribuir y cómo **compilar tu propia app** ([COMPILAR.md](COMPILAR.md)), con un
  texto listo para pedir ayuda a Claude Code o Codex.

**Probado y descartado (no entra porque no mejoraba nuestras pruebas):** dos modelos de puntos del campo y un detector
de balón de Hugging Face; SAM 2.1 (sigue bien a los jugadores, pero es demasiado lento en un Mac).

---

## English

### 0.9.4 · 28 Nov 2026 · standard exports
- **Tracking in Metrica format** ("Data and export" tab): player and ball positions at 25 fps, which open with kloppy,
  codeball, socceraction and other analysis libraries.
- **Video clips as Sportscode XML**: tactical moments, phases, shots and goals as tagged clips, importable into
  Sportscode/Hudl, Nacsport or LongoMatch alongside the video.
- **Fix:** in the Mac app, CSV and JSON exports weren't saved; they now go to Downloads.

### 0.9.3 · 28 Nov 2026 · automatic shirt numbers
- **Shirt numbers are read automatically when the analysis finishes**, if the reader is installed ("Read shirt
  numbers" button the first time). The match can be opened while it reads. To turn it off: `PIZARRA_AUTO_NUMBERS=0`.

### 0.9.2 · 28 Nov 2026 · translation
- In English, the players table no longer shows Spanish words ("tramos", "min medidos").

### 0.9.1 · 28 Nov 2026 · security
- **Security:** Pizarra's local server only accepts requests addressed to your own Mac and, for anything that changes
  data, only from the app itself. This protects your matches from malicious web pages open at the same time in your
  browser (a technique called *DNS rebinding*). Updating is recommended.
- **1-minute corrections:** Pizarra shows the clearest pairs first and gives its opinion ("thinks yes / no / isn't
  sure"), based on how similar the two crops look. The coach always decides.

### 0.9.0 · 28 Nov 2026 · first public version (beta, research project)
**Installation**
- Self-contained Mac app: no need to install Python or anything else. Downloads as `Pizarra.dmg`, with a direct link
  to the latest version.
- Models download with one button (1 GB). If you upload a match without them, Pizarra downloads them itself.
- Error messages without jargon (no internet, disk full, damaged file).
- "Read before installing" box: what Pizarra is and why macOS warns you the first time.

**Analysis**
- Tracking with camera-motion compensation, tiled detection and segment joining for amateur cameras (tripod, mast,
  Veo, Reeplayer…).
- **New shirt-number reader: Qwen3-VL-4B.** Reads as well as the previous one in our tests, 2.5 times faster and with
  half the download (2.9 GB instead of 5.7).

**Reliability**
- **"beta"** tag next to every figure that doesn't have a measured error yet, with the explanation on hover.
- **1-minute corrections:** the app asks "is this the same player?" with two crops and a yellow outline; every "yes"
  joins their segments.
- **Compare with GPS:** if your club uses vests or watches (GPX or TCX), it measures the real distance and speed error.

**Helping improve Pizarra (always voluntary)**
- Anonymous report (numbers only), model test with your marked points, and GPS comparison.
- Package of frames with heads blurred for retraining, under the data contribution agreement.

**Documentation**
- Spanish and English in the app and in each page's first-run guide.
- Limitations explained, how to contribute and how to **build your own app** ([COMPILAR.md](COMPILAR.md)), with a
  ready-made prompt to ask Claude Code or Codex for help.

**Tested and discarded (not included because they didn't improve our tests):** two pitch-keypoint models and a ball
detector from Hugging Face; SAM 2.1 (tracks players well, but too slow on a Mac).
