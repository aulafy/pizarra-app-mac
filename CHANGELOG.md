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

### 0.12.0 · en desarrollo (rama principal; todavía sin `Pizarra.dmg`)
- **Cada jugador en su equipo:** Pizarra mira la camiseta de cada persona cada 0,4 s, reconoce que la misma camiseta al sol y
  a la sombra es del mismo equipo, y corta el seguimiento si salta a un rival en un cruce. En 1167 recortes de 9 vídeos
  etiquetados a mano, el acierto pasó del 81,7 al 98,2 %, y los asignados al rival del 18,3 al 1,1 %. Con equipaciones
  casi iguales (blanco contra amarillo claro) falla aún entre un 5 y un 9 %, y ahora la app te avisa para que revises los
  equipos. En los ya analizados, pulsa «Actualizar cifras»: tarda unos minutos y conserva tus nombres y correcciones.
- **Sin jugadores repetidos:** a veces la misma persona llevaba dos recuadros a la vez y contaba doble en los metros y en el
  número de jugadores (entre el 0,7 y el 1,4 % de las detecciones en cuatro partidos amateur).
- **El balón es el que se mueve:** el punto de penalti, una mancha del césped o el balón de repuesto en la banda ya no cuentan como
  balón. En 6 partidos amateur eran entre el 11 y el 51 % de los candidatos. Sale balón durante menos tiempo que antes, porque
  parte era falso. En un partido con un balón de repuesto a la vista aparecieron 11 jugadas que antes tapaba. En los saques se
  guarda el último segundo. Un balón de otro juego que se mueva junto a la banda todavía puede confundirse.
- **Menos botas confundidas con el balón:** el balón se elige por el camino que sigue, no por el candidato más claro de cada
  fotograma. En imágenes de dos partidos apartadas para la prueba acierta 70 de 75 (antes 67) y señala otra cosa 4 veces (antes
  22). La búsqueda con zoom solo acepta lo que aparece donde se esperaba. En 10 minutos de un partido, los pases y pérdidas
  bajan de 34 a 16: la mayoría de los que se van eran botas, pero 3 o 4 parecían buenos. Aún faltan jugadas reales.
- **Quien mira desde la banda ya no cuenta como jugador:** público, técnicos y suplentes parados junto a la línea. En el partido más
  afectado, quienes salían en el campo sin equipo bajan de 4,2 a 3,1 a la vez; en los equipos casi no cambia (de 9,4 a 9,3). Aún
  puede salir quien se mueve por la banda.
- **El Mac ya no se duerme durante un análisis:** antes, con el reposo automático, un partido largo se quedaba parado. La pantalla
  sí se apaga; con la tapa cerrada se duerme igual.
- **Las cifras de un partido entero se calculan antes:** el control del campo, que en 90 minutos podía llevar unas dos horas, usa varios
  núcleos. En los primeros 7,6 minutos de un partido, de 379 a 169 segundos, con el mismo resultado.
- **Marcar el campo a mano tarda mucho menos en partidos largos:** se aprovecha el movimiento de la cámara que ya midió el análisis, en
  vez de recorrer el vídeo entero otra vez.
- **El campo marcado a mano ya sirve para un partido entero:** en vídeos largos las líneas podían salir torcidas porque se comparaban muy
  pocas imágenes. En un partido de 96 minutos, marcando solo 10 de la primera parte, ahora encajan también en la segunda.
- **La app dice en qué fase va el análisis en cuanto empieza:** antes, en una fase larga podía seguir enseñando la anterior y parecer
  colgada.
- **Pequeñas mejoras:** la app explica que el porcentaje de balón cuenta también el juego parado, da un consejo más para grabar
  (el público, a tu espalda) y la guía de bienvenida ya no tapa la ventana de subir partido.
- **Menos recuadros falsos:** se descartan los que son anchos y bajos casi todo el tiempo: focos, vallas y gente sentada (hasta
  el 2,4 % de las detecciones en un partido amateur, sin perder ninguno de los 110 jugadores comprobados). La gente de pie junto
  a la banda todavía puede contar como jugador.
- **Pases y pérdidas más limpios:** con los equipos corregidos, en 10 minutos de un partido amateur las camisetas coinciden con
  el pase o la pérdida en 18 de 24 jugadas; antes, en 12 de 22. Es un solo partido, mirado a mano: sigue en «beta».
- **Nota de calibración con imágenes marcadas:** ya no sale «dudosa» cuando tus marcas, el fondo y las líneas coinciden.
- **Llegadas al área sin repetir:** un rebote o un segundo de balón sin dueño ya no cuentan como otra llegada. En tres
  partidos amateur de prueba pasaron de 54 a 45. En los ya analizados, pulsa «Actualizar cifras».

### 0.11.0 · 22-12-2026
- **Arreglo importante:** en la 0.10.0, las distancias, las velocidades y la posesión salían vacías o a cero al analizar
  1 de cada 2 fotogramas, que es lo normal. Los partidos ya analizados no hay que repetirlos: al abrirlos sale
  «Actualizar cifras», que las rehace en unos minutos.
- **Distancias y velocidades más ajustadas:** con la cámara baja, un pequeño temblor del recuadro de un jugador lejano se
  sumaba como metros corridos. Ahora Pizarra tiene en cuenta cuánto vale un píxel en cada zona del campo. En una prueba
  con recorridos reales de un partido profesional vistos con una cámara simulada a 3,6 m de altura, el exceso de
  distancia bajó de entre un 19 y un 48 % a entre un 2 y un 10 %, según el temblor. Aún no está comprobado con GPS en
  un partido amateur. En los partidos ya analizados, pulsa «Actualizar cifras».
- **Opciones de pase (experimental):** en «Revisar pases», un minicampo con los compañeros que había al soltar el balón,
  la probabilidad de que llegara el pase a cada uno y la opción de más valor. Calibrado con 391 pases y pérdidas de 7
  partidos amateur: AUC 0,81 fuera de muestra. En el informe, «Decisiones con el balón».
- **Dominio por zonas (beta):** el campo en 18 zonas con el equipo que llega antes a cada una, en el análisis y en el
  informe; pulsa una zona para ver en el vídeo cuándo se dominó más. En un partido simulado, 6 puntos de error mediano
  por zona.
- **Sigue donde iba:** si se va la luz o se cierra Pizarra, el análisis continúa desde el último guardado (cada 5 minutos).
- **Aviso de campo mal situado:** la nota de calibración cuenta también el círculo y las medialunas y descuenta los
  aciertos por azar. Algunos partidos que salían como «buena» pasarán a «dudosa» o «mala»: antes el aviso fallaba.
- **Calibrar marcando 2 o 3 imágenes:** si la cámara gira y hace zoom sin cambiar de sitio, Pizarra reconoce el fondo
  (árboles, gradas, casas) para saber hacia dónde mira en cada momento, también donde no se ve ninguna línea, y tus
  marcas y las líneas de todo el vídeo fijan dónde está. Corrige la curvatura de la lente, calcula las medidas del
  campo, avisa de los puntos que no cuadran y enseña el campo visto desde arriba para que lo compruebes. Probado en
  10 minutos de un partido amateur: marcando 2 imágenes, el error mediano en una tercera fue de 0,3 a 0,8 m, con puntos
  sueltos de varios metros en el lado lejano, y se situó el 99 % del vídeo o más (la calibración automática, el 54 %).
- **Más fiable:** la cola de análisis no se bloquea si falla una limpieza; el análisis del movimiento corrige ángulos,
  apoyos y la alineación de fotogramas; los dorsales usan la misma regla para cortar y unir tramos.
- **Fuera:** las herramientas de voz con Breeze (licencia no comercial).

### 0.10.0 · 21-12-2026
**Pizarra está en desarrollo continuo.** Desde el 21-12-2026 todas las mejoras del análisis se publican aquí, también
los bancos de prueba con los que las medimos.
- **Biblioteca:** partidos grabados en varios archivos, tiempo restante, cancelar un análisis y conservar el anterior
  si el nuevo falla; aviso antes de quedarse sin disco.
- **Cuaderno técnico** compartido para pases, notas de jugadores y planes, con copia diaria y recuperación automática.
- **Páginas nuevas:** revisar equipos, seguir la temporada y revisar los pases uno a uno contra el vídeo.
- **Hoja para el primer entrenador** en el informe (conclusiones, mantener, corregir, jugadas clave con enlace al
  momento) y PDF breve.
- **Calibración guiada**, vídeos de resumen y exportación de un partido en un solo archivo.
- **Cifras más claras:** la posesión y los datos por jugador dicen cuánto vídeo cubren; si falta una gráfica o una
  cifra, el informe explica por qué. Comparar dos periodos en el resumen.
- **Detección:** se descartan coches y otros objetos anchos que el detector confundía con jugadores.
- **Dorsales:** segundo lector opcional con Molmo3 (Ollama, Apache-2.0) para los casos dudosos; solo acepta un número
  que también vio el lector propio.
- **Herramientas de medida:** comparador de detectores con la verdad de SoccerTrack (jugadores y balón) y banco de
  jugadores que salen de cámara.

### 0.9.5 · 01-12-2026 · análisis del movimiento (experimental)
- **Análisis del movimiento · experimental** (botón «Movimiento» en el partido): elige un tramo corto en el que un
  jugador se vea grande y obtén un informe local con su esqueleto sobre el vídeo, ángulos de rodilla, cadera y
  tobillo, inclinación del tronco, apoyos, cadencia, asimetría izquierda/derecha y gestos (golpeo, aterrizaje).
  **Fase inicial de desarrollo:** cifras aproximadas en 2D que pueden tener errores importantes. **No es un producto
  sanitario** ni sirve para diagnosticar, prevenir o tratar lesiones. Modelos de pose RTMPose (Apache-2.0, OpenMMLab),
  ~146 MB, que se descargan desde la propia página.
- **Equipos más fiables** con petos, de noche o con focos: si el reparto por apariencia sale desequilibrado, se usa el
  color del torso de cada jugador, y el árbitro deja de contar en un equipo (#3).
- **La calibración se comprueba con los jugadores**: si salen amontonados o fuera del campo, esos momentos se quedan
  sin posiciones y la calidad deja de marcarse como «buena» (#4).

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

### 0.12.0 · in development (main branch; no `Pizarra.dmg` yet)
- **Every player on the right team:** Pizarra looks at each person's shirt every 0.4 s, recognises that the same shirt in
  sun and in shade belongs to one team, and cuts the track if it jumps to an opponent when players cross. On 1,167
  hand-labelled crops from 9 videos, correct team went from 81.7% to 98.2%, and crops given to the opponent from 18.3% to
  1.1%. With near-identical kits (white against pale yellow) it still gets 5–9% wrong, and the app now tells you to
  review the teams. For matches you already analysed, press "Update figures": it takes minutes and keeps your names and corrections.
- **No repeated players:** sometimes the same person carried two boxes at once and counted twice in metres and in the number
  of players (0.7–1.4% of detections in four amateur matches).
- **The ball is the one that moves:** the penalty spot, a mark on the grass or a spare ball by the touchline no longer count as the
  ball. In 6 amateur matches they were between 11 and 51% of the candidates. The ball is now located for less time than before,
  because part of it was false. In a match with a spare ball in view, 11 plays it used to hide showed up. For kicks from a
  standing ball, the last second is kept. A ball from another game moving by the touchline can still be mistaken for it.
- **Fewer boots mistaken for the ball:** the ball is now chosen by the path it follows, not by the clearest candidate in each frame.
  On held-out images from two matches it gets 70 of 75 right (67 before) and points at something else 4 times (22 before). The
  zoomed search only accepts what shows up where it was expected. In 10 minutes of one match, passes and turnovers drop from 34
  to 16: most of those removed were boots, but 3 or 4 looked real. Real plays are still missing.
- **People watching from the touchline no longer count as players:** spectators, coaches and substitutes standing by the line. In the
  most affected match, people shown on the pitch without a team drop from 4.2 to 3.1 at a time; the teams barely change (9.4 to 9.3).
  Anyone moving along the line can still appear.
- **The Mac no longer goes to sleep during an analysis:** before, automatic sleep could pause a long match. The display still turns
  off, and closing the lid still puts it to sleep.
- **The figures of a full match are worked out sooner:** the pitch check, which could take about two hours for 90 minutes, now uses
  several cores. On the first 7.6 minutes of a match, from 379 to 169 seconds, with the same result.
- **Marking the pitch by hand is much quicker on long matches:** it reuses the camera movement already measured by the analysis
  instead of going through the whole video again.
- **A pitch marked by hand now works for a full match:** on long videos the lines could come out skewed because too few frames were
  compared. On a 96-minute match, marking only 10 minutes of the first half, they now fit in the second half too.
- **The app shows each analysis step as soon as it starts:** before, during a long step it could keep showing the previous one and
  look stuck.
- **Small improvements:** the app explains that the ball percentage also counts stoppages, gives one more filming tip
  (spectators behind you), and the welcome guide no longer covers the upload window.
- **Fewer false boxes:** boxes that are wide and low almost all the time are dropped: floodlights, fences and seated people (up to
  2.4% of detections in one amateur match, without losing any of the 110 players checked). People standing by the touchline can
  still count as players.
- **Cleaner passes and turnovers:** with the teams corrected, in 10 minutes of an amateur match the shirts agree with the pass or
  turnover in 18 of 24 plays; before, 12 of 22. It is a single match checked by hand: still “beta”.
- **Rating of calibrations with marked images:** no longer “doubtful” when your marks, the background and the lines agree.
- **Box entries counted once:** a rebound or a second without a clear owner no longer counts as another entry. In three
  amateur test matches they went from 54 to 45. For matches already analysed, press "Update figures".

### 0.11.0 · 22 Dec 2026
- **Important fix:** in 0.10.0, distances, speeds and possession came out empty or zero when analysing 1 of every 2
  frames, which is the default. Matches you already analysed don't need to be redone: open them and press "Update
  figures", which rebuilds them in minutes.
- **Closer distances and speeds:** with a low camera, a slight wobble in the box of a far-away player was added up as
  metres run. Pizarra now takes into account how much a pixel is worth in each part of the pitch. In a test with real
  player paths from a professional match, seen through a simulated camera 3.6 m high, the excess distance fell from
  19–48% to 2–10%, depending on the wobble. It has not been checked against GPS in an amateur match yet. For matches
  you already analysed, press "Update figures".
- **Pass options (experimental):** in the pass review, a mini pitch with the teammates in view when the ball was
  released, the chance each pass arrives and the highest-value option. Calibrated on 391 passes and turnovers from 7
  amateur matches: out of sample AUC 0.81. In the report, "Decisions on the ball".
- **Control by zone (beta):** the pitch in 18 zones showing which team gets to each one first, in the analysis and the
  report; click a zone to see on video when it was most dominated. In a simulated match, 6 points of median error per zone.
- **Picks up where it left off:** after a power cut or if Pizarra closes, the analysis resumes from its last save (every
  5 minutes).
- **Misplaced-pitch warning:** the calibration score now counts the circle and the penalty arcs, and discounts matches
  that happen by chance. Some matches rated “good” will become “doubtful” or “poor”: the old warning missed them.
- **Calibrate by marking 2 or 3 images:** if the camera pans and zooms from one spot, Pizarra recognises the background
  (trees, stands, houses) to know where it points at every moment, even with no line in view; your marks and the lines
  of the whole video fix where it stands. It corrects lens curvature, works out the pitch size, flags points that don't
  fit and shows the pitch from above so you can check it. Tested on 10 minutes of an amateur match: marking 2 images,
  the median error on a third was 0.3 to 0.8 m, with single points several metres off on the far side, and at least
  99 % of the video was placed (automatic calibration: 54 %).
- **More reliable:** the analysis queue no longer stalls when a clean-up fails; the movement analysis fixes angles,
  foot contacts and frame alignment; shirt numbers use one rule for splitting and joining tracklets.
- **Removed:** the Breeze voice tools (non-commercial licence).

### 0.10.0 · 21 Dec 2026
**Pizarra is under continuous development.** From 21 Dec 2026 every improvement to the analysis is published here,
including the benchmarks we measure it with.
- **Library:** matches recorded in several files, time left, cancel an analysis and keep the previous one if the new
  one fails; a warning before you run out of disk space.
- **Shared coach's notebook** for passes, player notes and plans, with a daily backup and automatic recovery.
- **New pages:** review teams, follow the season, and check passes one by one against the video.
- **Sheet for the head coach** in the report (conclusions, keep, fix, key moments linking to the video) and a short PDF.
- **Guided calibration**, highlight videos and one-file match export.
- **Clearer figures:** possession and player data say how much of the video they cover; when a chart or figure is
  missing, the report says why. Compare two periods in the summary.
- **Detection:** cars and other wide objects the detector mistook for players are dropped.
- **Shirt numbers:** optional second reader with Molmo3 (Ollama, Apache-2.0) for doubtful cases; it only accepts a
  number our own reader also saw.
- **Measuring tools:** detector comparison against SoccerTrack ground truth (players and ball) and a benchmark for
  players who leave the camera view.

### 0.9.5 · 1 Dec 2026 · movement analysis (experimental)
- **Movement analysis · experimental** ("Movement" button on the match page): pick a short stretch where a player
  is seen large and get a local report with their skeleton over the video, knee, hip and ankle angles, trunk lean,
  foot contacts, cadence, left/right asymmetry and actions (kicks, landings). **Early stage of development:**
  approximate 2D figures that can have large errors. **Not a medical device**, and not for diagnosing, preventing or
  treating injuries. RTMPose pose models (Apache-2.0, OpenMMLab), ~146 MB, downloaded from the page itself.
- **More reliable teams** with bibs, at night or under floodlights: if the appearance-based split is unbalanced, each
  player's torso colour is used instead, and the referee no longer counts for a team (#3).
- **Calibration is checked against the players**: if they pile up or fall off the pitch, those moments get no
  positions and the quality is no longer reported as "good" (#4).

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
