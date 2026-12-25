/* Guía inicial: la primera vez que se abre cada página, una tarjeta señala cada elemento importante y explica para
 * qué sirve. Se puede saltar y se vuelve a ver con el botón «?» de la cabecera. Textos en español; en inglés los
 * traduce i18n.js (t()). Se recuerda por página en este navegador. */
(function () {
  const page = (location.pathname.split("/").pop() || "index.html").replace(".html", "") || "index";
  const STEPS = {
    index: [
      [null, "Bienvenido a Pizarra", "Analiza vídeos de tus partidos en este ordenador: jugadores en el campo, posesión, forma del equipo, físico e informe para el entrenador. Nada se sube a internet."],
      ["#uploadBtn", "Subir partido", "Empieza aquí: elige el vídeo, indica el formato (fútbol 11, 8, 7…) y los colores de los equipos. Dentro tienes los consejos para grabar bien."],
      [".search, input[type=search], #search", "Buscar", "Encuentra un partido por equipo, competición o campo."],
      ["[data-status]", "Filtros", "Todos, solo los listos o los que se están analizando. La tarjeta dice cuánto queda: un partido entero lleva horas."],
      [".match-actions .btn.primary", "Abrir análisis", "El vídeo con los jugadores marcados, el minimapa y todas las métricas del partido."],
      [".match-actions a[href^='informe']", "Informe", "Resumen para el entrenador, listo para guardar en PDF."],
      ["[data-menu]", "Más opciones", "Cambiar los nombres de los equipos, leer dorsales, poner el resultado, calibrar el campo o borrar el partido."],
    ],
    partido: [
      ["#videoWrap", "El vídeo", "Cada jugador lleva un círculo con el color de su equipo y, si se sabe, su dorsal o nombre («¿#6?» es probable). Haz clic en un jugador para ver sus datos."],
      ["#playBtn", "Reproducir", "Espacio para reproducir o pausar; flechas para ir fotograma a fotograma (con Mayús, de segundo en segundo)."],
      ["[data-toggle]", "Capas", "Enciende o apaga etiquetas, balón, forma del equipo, estela y líneas del campo."],
      ["#timeline", "Línea de tiempo", "Quién tiene el balón en cada momento, pases y pérdidas. Haz clic para saltar a ese momento."],
      ["#minimap", "Campo en vivo", "Dónde está cada jugador sobre el campo. Los círculos huecos son posiciones estimadas (jugador tapado)."],
      [".tabs", "Pestañas", "Resumen del partido, jugadores, fases de juego, momentos tácticos para revisar, eventos, contexto y exportar datos. En «Jugadores», «Correcciones de 1 minuto» te pregunta si dos recuadros son el mismo jugador: cada «sí» junta sus datos."],
      ["#calibWarn", "Calidad de la calibración", "Si el campo no se reconoce bien en parte del vídeo, ahí no hay datos. Puedes mejorarlo marcando unos puntos en «Calibrar»."],
      ["#navExtra", "Análisis, Calibrar e Informe", "Cambia entre el análisis, la calibración del campo y el informe del partido."],
    ],
    informe: [
      [null, "Informe del partido", "Lo más importante del partido en una página: comparativa de equipos, posesión, intensidad, red de pases, momentos a revisar y físico."],
      ["#teamSeg", "Equipo", "Elige de qué equipo es el informe."],
      ["#pdfBtn", "Guardar en PDF", "Genera el informe en PDF para imprimirlo o enviarlo."],
      ["#quality", "Cómo se ha calculado", "Al final, cuánto del vídeo tiene datos fiables: léelo antes de sacar conclusiones."],
    ],
    calibrar: [
      [null, "Calibrar el campo", "Si las líneas verdes no encajan con las del campo, aquí se corrige marcando unos puntos."],
      ["#plan", "1 · Elige en el plano", "Un punto (esquina, corte de líneas) o una línea (banda, línea central)."],
      ["#frameWrap", "2 · Márcalo en la imagen", "Haz clic donde está ese punto en el vídeo. En una línea vale cualquier sitio de su recorrido."],
      ["#slider", "3 · Otros fotogramas", "Repite en 2 o 3 momentos distintos, sobre todo si la cámara gira."],
      ["#applyBtn", "4 · Aplicar", "Recalcula el partido con la nueva calibración."],
    ],
    equipos: [
      [null, "Revisar equipos", "Pizarra separa los equipos por el color de la camiseta y a veces se equivoca. Un par de minutos aquí mejoran la posesión, los pases y el informe."],
      ["#legend", "Colores", "El borde de cada recuadro dice en qué grupo está: un equipo, el otro, portero, árbitro o no es un jugador."],
      ["#grid", "Corregir", "Haz clic en un recuadro para pasarlo al grupo siguiente. Los que llevan «?» son los más dudosos: empieza por ellos. Se guarda solo."],
      ["#teamsOk", "Confirmar", "Cuando estén bien, confírmalo y vuelve a verse la posesión en todas las páginas."],
    ],
    evolucion: [
      [null, "Cuaderno del entrenador", "Del partido al próximo entrenamiento: revisa jugadas, escribe el plan y compara con partidos anteriores. Se guarda con el partido, en este Mac."],
      ["#metrics", "Cifras del equipo", "Cada una dice sobre qué parte del vídeo se ha calculado. En pases y pérdidas solo cuentan las jugadas que confirmas."],
      ["#plays", "Jugadas", "Lo que Pizarra ha encontrado queda pendiente hasta que lo miras. Elige una para verla en el vídeo."],
      ["#judge", "Tu decisión", "Confirma o descarta la jugada, di quién participa y deja un comentario."],
      ["#prompt", "Plan de entrenamiento", "Qué mantener, qué entrenar y cómo lo comprobarás en el próximo partido."],
      ["#link", "Histórico", "Une este partido con los anteriores del mismo equipo para ver su evolución."],
    ],
  };
  const steps = STEPS[page];
  if (!steps) return;
  const KEY = `pizarra.tour.${page}`;
  const tr = (s) => (window.t ? window.t(s) : s);

  const css = document.createElement("style");
  css.textContent = `
  .tour-ring{position:fixed;z-index:9998;border:2px solid #9be26b;border-radius:10px;box-shadow:0 0 0 9999px rgba(0,0,0,.55);pointer-events:none;transition:all .2s}
  .tour-card{position:fixed;z-index:9999;max-width:340px;background:#141a17;color:#e8efe9;border:1px solid #2c3a31;border-radius:12px;padding:14px 16px;font:14px/1.45 system-ui,sans-serif;box-shadow:0 10px 30px rgba(0,0,0,.5)}
  @media print{.tour-ring,.tour-card,.tour-help{display:none!important}}   /* nunca en el PDF ni al imprimir */
  .tour-card h4{margin:0 0 6px;font-size:15px}
  .tour-card p{margin:0 0 12px;color:#b9c6bd}
  .tour-card .row{display:flex;gap:8px;align-items:center}
  .tour-card .row span{flex:1;font-size:12px;color:#7f8f84}
  .tour-card button{font:inherit;font-size:13px;border-radius:8px;padding:5px 12px;cursor:pointer;border:1px solid #2c3a31;background:transparent;color:#e8efe9}
  .tour-card button.next{background:#9be26b;color:#0b0f0d;border-color:#9be26b;font-weight:600}
  .tour-help{margin-left:6px;width:28px;height:28px;border-radius:50%;border:1px solid #2c3a31;background:transparent;color:inherit;cursor:pointer;font-weight:700}`;
  document.head.appendChild(css);

  let i = 0, ring, card;
  const visible = (el) => { if (!el) return false; const r = el.getBoundingClientRect(); return r.width > 4 && r.height > 4 && !el.closest("[hidden]"); };
  const live = () => steps.filter(([sel]) => !sel || visible(document.querySelector(sel)));

  function end() { ring?.remove(); card?.remove(); ring = card = null; try { localStorage.setItem(KEY, "1"); } catch { /* */ } }
  function show() {
    const S = live();
    if (i >= S.length) return end();
    const [sel, title, text] = S[i];
    cur = sel;
    const el = sel && document.querySelector(sel);
    if (el) el.scrollIntoView({ block: "center" });
    ring ??= Object.assign(document.createElement("div"), { className: "tour-ring" });
    card ??= Object.assign(document.createElement("div"), { className: "tour-card" });
    document.body.append(ring, card);
    card.innerHTML = `<h4></h4><p></p><div class="row"><span></span><button class="skip"></button><button class="next"></button></div>`;
    card.querySelector("h4").textContent = tr(title);
    card.querySelector("p").textContent = tr(text);
    card.querySelector(".row span").textContent = `${i + 1} / ${S.length}`;
    card.querySelector(".skip").textContent = tr("Saltar");
    card.querySelector(".next").textContent = tr(i + 1 < S.length ? "Siguiente" : "Entendido");
    card.querySelector(".skip").onclick = end;
    card.querySelector(".next").onclick = () => { i++; show(); };
    card.setAttribute("role", "dialog"); card.setAttribute("aria-label", tr("Guía")); card.querySelector(".next").focus({ preventScroll: true });
    place();
  }
  // la página se vuelve a pintar (la lista se refresca, el vídeo carga): el recuadro y la tarjeta siguen al elemento
  let cur = null;
  function place() {
    if (!card) return;
    if (document.querySelector(".modal-bg:not([hidden]), dialog[open]")) return end();   // ha abierto un formulario: la guía no lo tapa (queda en «?»)
    const el = cur && document.querySelector(cur);
    let r;
    if (el) {
      r = el.getBoundingClientRect();
      if (r.bottom < 0 || r.top > innerHeight) { el.scrollIntoView({ block: "center" }); r = el.getBoundingClientRect(); }
      Object.assign(ring.style, { display: "", left: `${r.left - 6}px`, top: `${r.top - 6}px`, width: `${r.width + 12}px`, height: `${r.height + 12}px` });
    } else {
      r = { left: innerWidth / 2 - 170, right: innerWidth / 2 + 170, top: innerHeight * 0.35, bottom: innerHeight * 0.35 };
      Object.assign(ring.style, { display: "", left: "50%", top: "40%", width: "0px", height: "0px" });
    }
    // tarjeta debajo del elemento (o encima si no cabe), dentro de la ventana
    const cw = Math.min(340, innerWidth - 24), ch = card.offsetHeight || 150;
    let top = r.bottom + 14; if (top + ch > innerHeight - 10) top = Math.max(10, r.top - ch - 14);
    card.style.left = `${Math.max(12, Math.min(innerWidth - cw - 12, r.left))}px`; card.style.top = `${top}px`;
  }
  (function loop() { place(); requestAnimationFrame(loop); })();
  window.pizarraTour = () => { i = 0; show(); };
  document.addEventListener("keydown", (e) => { if (card && e.key === "Escape") end(); });

  function addHelp() {
    const host = document.querySelector(".topbar, header");
    if (!host || document.getElementById("tourHelp")) return;
    const b = Object.assign(document.createElement("button"), { id: "tourHelp", className: "tour-help", type: "button", textContent: "?" });
    b.title = tr("Guía: para qué sirve cada parte de esta página");
    b.onclick = () => window.pizarraTour();
    host.appendChild(b);
  }
  function start() {
    addHelp(); setInterval(addHelp, 1500);
    let seen = false; try { seen = localStorage.getItem(KEY) === "1"; } catch { /* */ }
    // el PDF lo genera un Chrome sin cabeza que siempre es «primera vez»: sin guía (si no, tapa páginas enteras)
    if (/HeadlessChrome/.test(navigator.userAgent) || navigator.webdriver) seen = true;
    // si ya ha abierto un formulario, la guía no se pone encima: queda en «?»
    if (!seen) setTimeout(() => { if (!document.querySelector(".modal-bg:not([hidden]), dialog[open]")) window.pizarraTour(); }, page === "partido" || page === "informe" ? 2500 : 900);
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start); else start();
})();
