"use strict";

let matches = [];
let statusFilter = "all";
let pollTimer = null;
let openMenu = null;

renderTopbar("library");
const PUBLIC = window.PIZARRA_EDITION === "public";   // copia pública: sin páginas experimentales ni datos de ESPN
libraryNav("index");


const STAGE_TEXT = {
  transcode: "Convirtiendo vídeo", teams: "Identificando equipos", analysis: "Buscando jugadores y balón en el vídeo",
  post: "Analizando", export: "Preparando informe", numbers: "Leyendo dorsales",
};

function statusBadge(m) {
  if (m.status === "ready" && m.calib_quality === "mala") return `<span class="badge err" title="Las líneas del campo no coinciden: calibra el campo">Revisar calibración</span>`;
  if (m.status === "ready" && m.calib_quality === "dudosa") return `<span class="badge run" title="La calibración puede no ser precisa">Calibración dudosa</span>`;
  if (m.status === "ready") return m.demo ? `<span class="badge demo">Demostración</span>` : `<span class="badge ok">Listo</span>`;
  if (m.status === "error") return `<span class="badge err">${m.too_close ? "Demasiado cerca" : "Error"}</span>`;
  if (m.status === "queued") return `<span class="badge run">En cola</span>`;
  return `<span class="badge run">Procesando · ${fmt(100 * (m.progress || 0))} %</span>`;
}

function card(m) {
  const A = teamInfo(m, "A"), B = teamInfo(m, "B");
  const ready = m.status === "ready";
  const pa = m.possession?.A, pb = m.possession?.B;
  const metaBits = [m.competition, m.matchday ? `Jornada ${m.matchday}` : null, m.date ? fmtDate(m.date) : null, m.venue]
    .filter(Boolean).map(esc);
  const teamRow = (t) => `<div class="team"><i style="background:${t.color}"></i><span>${esc(t.name)}</span>${m.our === t.key ? "<em>TU EQUIPO</em>" : ""}
      ${ready && pa != null ? `<span class="pct">${fmt(m.possession[t.key])} %</span>` : ""}</div>`;
  let bottom;
  if (ready) {
    bottom = `${pa == null ? "" : `<div class="mini-poss" title="Posesión estimada"><i style="width:${pa}%;background:${A.color}"></i><i style="width:${pb}%;background:${B.color}"></i></div>`}
      <div class="match-actions">
        <a class="btn primary sm" href="partido.html?id=${encodeURIComponent(m.id)}">Abrir análisis</a>
        <a class="btn sm" href="informe.html?id=${encodeURIComponent(m.id)}">Informe</a>
        ${m.demo ? "" : `<div class="more"><button class="icon-btn" style="width:28px;height:28px" data-menu="${esc(m.id)}" aria-label="Más opciones"><svg class="icon" viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" aria-hidden="true"><path d="M5 10h.01M10 10h.01M15 10h.01" stroke-width="2.5"/></svg></button></div>`}
      </div>`;
  } else if (m.status === "error") {
    bottom = `<div class="err-text">${esc(m.error || "Error desconocido")}</div>
      <div class="match-actions">${m.needs_calibration ? `<a class="btn sm primary" href="calibrar.html?id=${encodeURIComponent(m.id)}">Calibrar el campo</a>` : ""}
        <button class="btn sm${m.needs_calibration ? "" : " primary"}" data-do="reanalyze" data-id="${esc(m.id)}">${m.too_close ? "Analizar de todas formas" : "Reintentar"}</button><div class="more" style="flex:none"><button class="btn sm" data-menu="${esc(m.id)}">Opciones</button></div></div>`;
  } else {
    bottom = `<div class="progress"><div class="bar"><i style="width:${100 * (m.progress || 0)}%"></i></div>
      <span class="small muted">${m.status === "queued" ? "Esperando turno…" : `${esc(m.step || STAGE_TEXT[m.stage] || "Procesando")}…`}</span>${m.status === "processing" && m.eta != null ? `<span class="small muted eta">${etaText(m.eta)}</span>` : ""}</div>
      <div class="match-actions">${PUBLIC || m.status === "queued" ? "" : `<a class="btn sm" href="en-directo.html?id=${encodeURIComponent(m.id)}">Ver en directo</a>`}<button class="btn sm" data-do="cancel" data-id="${esc(m.id)}">Cancelar</button></div>`;
  }
  return `<article class="card match">
    <a class="thumb" ${ready ? `href="partido.html?id=${encodeURIComponent(m.id)}" aria-label="Abrir análisis" style="background-image:url('data/${encodeURIComponent(m.id)}.jpg')"` : ""}>
      ${ready ? "" : `<div class="placeholder"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><rect x="3" y="5" width="18" height="14" rx="2"/><path d="M10 9l5 3-5 3z"/></svg></div>`}
      ${m.seconds ? `<span class="dur">${mmss(m.seconds)}</span>` : ""}
    </a>
    <div class="match-body">
      <div class="match-status">${statusBadge(m)}${!ready ? "" : pa != null ? `<span>Posesión ${m.possession_share == null ? "estimada" : possessionNote(m.possession_share)}</span>`
        : m.teams_doubtful ? `<a href="equipos.html?id=${encodeURIComponent(m.id)}">Revisa los equipos para ver la posesión</a>` : "<span>Sin posesión estimada</span>"}</div>
      <div class="match-meta">${metaBits.join('<span class="dot">·</span>') || '<span>Sin datos del partido</span>'}</div>
      <div class="vs">${teamRow(A)}${teamRow(B)}</div>
      ${m.credit ? `<div class="credit">${esc(m.credit)}</div>` : ""}
      ${ready && (m.analysis_error || m.calib_error) ? `<div class="credit" style="color:var(--danger)">${esc(m.analysis_error || m.calib_error)}</div>` : ""}
      ${ready && m.numbers_error ? `<div class="credit" style="color:var(--danger)">${esc(m.numbers_error)}</div>` : ""}
      ${ready && !m.numbers_error && m.numbers_read ? `<div class="credit" title="${esc(m.numbers_read)}">Dorsales leídos ${m.numbers_at ? fmtDate(m.numbers_at.slice(0, 10)) : ""}</div>` : ""}
      ${bottom}
    </div>
  </article>`;
}

function groupKey(m) {
  if (m.demo) return { key: "zz-demo", title: "Clips de demostración", sub: "Vídeo de retransmisión de la Bundesliga (DFL) para probar Pizarra" };
  if (m.matchday) return { key: `a-${String(m.matchday).padStart(3, "0")}-${m.competition || ""}`, title: `Jornada ${m.matchday}`, sub: m.competition || "" };
  return { key: `b-${m.competition || "sin-competicion"}`, title: m.competition || "Partidos sin competición", sub: "Sin jornada asignada" };
}

// ---------- partidos de temporadas anteriores ----------
// Pizarra nunca borra sola: avisa una vez por temporada (empieza el 1 de julio) y el club decide.
function temporada(iso) { const [y, m] = String(iso || "").split("-").map(Number); return y && m ? (m >= 7 ? y : y - 1) : null; }
const hoyISO = () => { const d = new Date(); return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`; };
const esAntiguo = (m) => !m.demo && temporada(m.date || m.created) != null && temporada(m.date || m.created) < temporada(hoyISO());
function pintarAntiguos() {
  const v = matches.filter(esAntiguo), abierto = statusFilter === "antiguos", caja = $("antiguos");
  if (abierto && !v.length) { statusFilter = "all"; marcarFiltro(); return render(); }
  let visto = null; try { visto = localStorage.getItem("pizarra.antiguos"); } catch { /* */ }
  caja.hidden = !v.length || (visto === String(temporada(hoyISO())) && !abierto);
  if (caja.hidden) return;
  caja.innerHTML = `<span>${v.length === 1 ? "Hay 1 partido de temporadas anteriores." : `Hay ${v.length} partidos de temporadas anteriores.`} Guarda los que sigas necesitando y borra el resto: son vídeos de personas.</span>
    <span class="acc">${abierto ? `<button class="btn sm danger" data-ant="borrar">Borrar estos partidos…</button>` : `<button class="btn sm" data-ant="ver">Verlos</button>`}<button class="btn sm ghost" data-ant="no">${abierto ? "Volver" : "Ahora no"}</button></span>`;
}
function marcarFiltro() { document.querySelectorAll("[data-status]").forEach((x) => x.classList.toggle("active", x.dataset.status === statusFilter)); }
$("antiguos").onclick = async (e) => {
  const b = e.target.closest("[data-ant]"); if (!b) return;
  if (b.dataset.ant === "ver") { statusFilter = "antiguos"; $("search").value = ""; }
  else if (b.dataset.ant === "no") {
    if (statusFilter === "antiguos") statusFilter = "all";
    else try { localStorage.setItem("pizarra.antiguos", String(temporada(hoyISO()))); } catch { /* */ }
  } else {
    const v = matches.filter(esAntiguo), nombres = v.slice(0, 12).map((m) => `· ${teamInfo(m, "A").name} – ${teamInfo(m, "B").name}${m.date ? ` (${fmtDate(m.date)})` : ""}`).join("\n");
    if (!confirm(`¿Borrar ${v.length} ${v.length === 1 ? "partido" : "partidos"}?\n\n${nombres}${v.length > 12 ? "\n…" : ""}\n\nSe eliminan los vídeos y todos sus datos. No se puede deshacer. Las fichas siguen hasta 14 días en las copias de seguridad de este Mac.`)) return;
    b.disabled = true; let mal = 0;
    for (const m of v) { try { await api(`/api/matches/${encodeURIComponent(m.id)}`, { method: "DELETE" }); Notas.olvidar(m.id); } catch { mal++; } }
    toast(mal ? `No se pudieron borrar ${mal} partidos. Vuelve a intentarlo cuando no se estén analizando.` : "Partidos borrados", 5000);
    return refresh();
  }
  marcarFiltro(); render();
};

function render() {
  const q = $("search").value.trim().toLowerCase();
  const list = matches.filter((m) => {
    if (statusFilter === "antiguos" && !esAntiguo(m)) return false;
    if (statusFilter === "ready" && m.status !== "ready") return false;
    if (statusFilter === "processing" && !["queued", "processing", "error"].includes(m.status)) return false;
    if (!q) return true;
    const hay = [m.title, m.competition, m.venue, m.teams?.A?.name, m.teams?.B?.name].join(" ").toLowerCase();
    return hay.includes(q);
  });
  const groups = new Map();
  for (const m of list) {
    const g = groupKey(m);
    if (!groups.has(g.key)) groups.set(g.key, { ...g, items: [] });
    groups.get(g.key).items.push(m);
  }
  const ordered = [...groups.values()];
  // Jornadas: la más reciente primero; luego "otros"; demostración al final.
  ordered.sort((a, b) => {
    const rank = (g) => (g.key.startsWith("a-") ? 0 : g.key.startsWith("b-") ? 1 : 2);
    return rank(a) - rank(b) || b.key.localeCompare(a.key);
  });
  for (const g of ordered) g.items.sort((x, y) => (y.date || y.created || "").localeCompare(x.date || x.created || ""));
  $("groups").innerHTML = ordered.map((g) => `
    <section class="group">
      <div class="group-head"><h2>${esc(g.title)}</h2><span>${g.sub ? `${esc(g.sub)} · ` : ""}${g.items.length} ${g.items.length === 1 ? "partido" : "partidos"}</span></div>
      <div class="grid">${g.items.map(card).join("")}</div>
    </section>`).join("");
  $("empty").hidden = matches.length > 0;
  pintarAntiguos();
  if (matches.length && !list.length) $("groups").innerHTML = `<div class="empty-state"><h2>No hay partidos con estos filtros</h2><p class="muted">Prueba otra búsqueda o cambia el estado seleccionado.</p></div>`;
  const real = matches.filter((m) => !m.demo);
  $("heroSub").textContent = real.length
    ? `${real.length} ${real.length === 1 ? "partido subido" : "partidos subidos"}. Sube el vídeo de un partido y Pizarra calcula distancias, sprints, posesión, pases y la forma de cada equipo.`
    : "Sube el vídeo de un partido y Pizarra calcula distancias, sprints, posesión, pases y la forma de cada equipo.";
}

async function refresh() {
  clearTimeout(pollTimer);
  try { matches = await api("/api/matches"); }
  catch {                                                  // apagada o reiniciándose: lo dice y sigue intentándolo
    $("heroSub").textContent = "Pizarra no responde. Se vuelve a intentar solo.";
    pollTimer = setTimeout(refresh, 3000);
    return;
  }
  render();
  const busy = matches.some((m) => m.status === "queued" || m.status === "processing");
  if (busy) pollTimer = setTimeout(refresh, 3000);
}
// al volver a esta ventana, lo que se haya hecho en otra (no con un menú o un formulario abiertos)
document.addEventListener("visibilitychange", () => { if (!document.hidden && !openMenu && $("uploadModal")?.hidden !== false) refresh(); });

// ---------- cancelar y reintentar ----------
document.addEventListener("click", async (e) => {
  const b = e.target.closest("[data-do]");
  if (!b) return;
  const m = matches.find((x) => x.id === b.dataset.id), cancel = b.dataset.do === "cancel";
  if (cancel && !confirm(m?.stage === "numbers" ? "¿Cancelar la lectura de dorsales? Lo leído se guarda."
    : m?.processed || m?.possession ? "¿Cancelar? Se conserva el análisis anterior." : "¿Cancelar el análisis? El vídeo se guarda y podrás reintentarlo.")) return;
  b.disabled = true; if (cancel) b.textContent = "Cancelando…";
  try {
    await api(`/api/matches/${encodeURIComponent(b.dataset.id)}/${b.dataset.do}`, { method: "POST" });
    toast(cancel ? "Cancelado" : "En cola para volver a analizar");
  } catch (err) { toast(err.message, 5000); }
  refresh();
});

// ---------- menú de opciones ----------
document.addEventListener("click", async (e) => {
  const btn = e.target.closest("[data-menu]");
  if (openMenu && !e.target.closest(".menu")) { openMenu.remove(); openMenu = null; if (!btn) return; }
  if (btn) {
    const id = btn.dataset.menu;
    const menu = document.createElement("div");
    menu.className = "menu";
    menu.innerHTML = `<button data-act="rename">Cambiar nombres de los equipos…</button>
      ${PUBLIC ? "" : `<button data-act="official" title="Con la fecha y los nombres de los equipos: once, dorsales, cambios y goles del partido (datos públicos de ESPN); los nombres salen encima de los jugadores">Importar alineaciones oficiales</button>`}
      <button data-act="report" title="Envía solo números sobre cómo ha ido el análisis (tipo de vídeo, calidad, tiempos), sin vídeo ni nombres, para que Pizarra mejore con cámaras como la tuya">Enviar informe anónimo</button>
      <button data-act="share" title="Prepara un paquete anónimo (unos fotogramas con las cabezas difuminadas y sus marcas, sin vídeo ni nombres) para enviarlo y mejorar los modelos">Compartir para mejorar Pizarra…</button>
      <button data-act="numbers" title="Sin alineación oficial (fútbol amateur): lee los dorsales con un modelo de visión del ordenador y pone «#7» (o el nombre de la plantilla) encima de cada jugador. Tarda: hasta 45 min; se puede repetir para seguir">Leer dorsales</button>
      <button data-act="result" title="Para retransmisiones sin marcador en pantalla: el resultado que se enseña en el análisis y el informe">Resultado final…</button>
      <button data-act="swap" title="Si el análisis ha llamado A al equipo que subiste como B (A es la equipación más clara)">Intercambiar nombres de los equipos</button>
      <button data-act="calibrate">Calibrar campo</button><button data-act="reanalyze" title="Desde el vídeo original. Si algo falla, se conserva el análisis de ahora">Volver a analizar</button><button data-act="export" title="Un archivo con el vídeo, el análisis y tus notas, para abrirlo en otro Mac con Pizarra o guardarlo fuera">Exportar partido</button><button data-act="delete" class="danger">Borrar partido…</button>`;
    btn.parentElement.appendChild(menu);
    openMenu = menu;
    if (e.detail === 0) menu.querySelector("button").focus();   // abierto con el teclado
    menu.onclick = async (ev) => {
      if (ev.target.dataset.act === "export") {
        openMenu?.remove(); openMenu = null;
        toast("Preparando el archivo. La descarga empieza en unos segundos.", 6000);
        const url = `/api/matches/${encodeURIComponent(id)}/paquete`;
        if (window.pywebview?.api?.save_file) {              // app de Mac: a Descargas, y se enseña en el Finder
          const m = matches.find((x) => x.id === id);
          const r = await window.pywebview.api.save_file(url, `${(m?.title || "Partido").replace(/[\\/:*?"<>|]+/g, " ").trim()}.pizarra`);
          toast(r.ok ? "Partido guardado en Descargas" : `No se pudo guardar: ${r.error}`, 6000);
          return;
        }
        const a = document.createElement("a"); a.href = url; a.download = ""; document.body.appendChild(a); a.click(); a.remove();
        return;
      }
      if (ev.target.dataset.act === "reanalyze") {
        openMenu?.remove(); openMenu = null;
        if (!confirm("¿Volver a analizar este partido? Tarda lo mismo que la primera vez. Tus correcciones se conservan.")) return;
        try { await api(`/api/matches/${encodeURIComponent(id)}/reanalyze`, { method: "POST" }); toast("En cola para volver a analizar"); }
        catch (err) { toast(err.message, 5000); }
        refresh();
        return;
      }
      if (ev.target.dataset.act === "calibrate") { location.href = `calibrar.html?id=${encodeURIComponent(id)}`; return; }
      if (ev.target.dataset.act === "rename" || ev.target.dataset.act === "swap") {
        // solo los nombres: el color de cada equipo es el de su equipación en el vídeo y se queda con sus datos
        const m = matches.find((x) => x.id === id);
        const A = teamInfo(m, "A").name, B = teamInfo(m, "B").name;
        let na = B, nb = A;
        if (ev.target.dataset.act === "rename") {
          na = prompt("Equipo A (equipación más clara en el análisis):", A); if (na == null) return;
          nb = prompt("Equipo B:", B); if (nb == null) return;
        }
        const teams = JSON.parse(JSON.stringify(m.teams || {}));
        teams.A = { ...(teams.A || {}), name: (na.trim() || A).slice(0, 40) };
        teams.B = { ...(teams.B || {}), name: (nb.trim() || B).slice(0, 40) };
        delete teams.A.short; delete teams.B.short;           // las iniciales salen del nombre nuevo
        try {
          await api(`/api/matches/${encodeURIComponent(id)}`, { method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ teams }) });
          toast("Nombres guardados");
        } catch (err) { toast(err.message); }
        openMenu?.remove(); openMenu = null;
        refresh();
        return;
      }
      if (ev.target.dataset.act === "official") {
        openMenu?.remove(); openMenu = null;
        toast("Buscando las alineaciones oficiales…", 6000);
        try {
          const r = await api(`/api/matches/${encodeURIComponent(id)}/official`, { method: "POST" });
          toast(`Alineaciones importadas: ${r.teams.A} ${r.result.A}–${r.result.B} ${r.teams.B} (${r.formations.A} · ${r.formations.B})`, 5000);
        } catch (err) { toast(`No se pudieron importar: ${err.message}`, 6000); }
        refresh();
        return;
      }
      if (ev.target.dataset.act === "report") {
        openMenu?.remove(); openMenu = null;
        try {
          const r = await api(`/api/matches/${encodeURIComponent(id)}/report`, { method: "POST" });
          if (r.sent) { toast("Informe anónimo enviado. ¡Gracias!", 5000); return; }
          if (r.mailto) {
            if (window.pywebview?.api?.open_external) window.pywebview.api.open_external(r.mailto); else location.href = r.mailto;
            toast("Se ha abierto el correo con el informe: solo tienes que pulsar Enviar. ¡Gracias!", 8000);
          } else toast(`Informe guardado en Descargas (${r.file}). Envíalo al correo de contacto de Pizarra (README). ¡Gracias!`, 9000);
        } catch (err) { toast(`No se pudo preparar el informe: ${err.message}`, 6000); }
        return;
      }
      if (ev.target.dataset.act === "share") {
        openMenu?.remove(); openMenu = null;
        const ok = confirm("Compartir para mejorar Pizarra\n\nSe prepara un paquete anónimo: unos 30 fotogramas reducidos, con las cabezas difuminadas, y sus marcas. Sin vídeo, nombres, equipos, fechas ni lugares. Se guarda en Descargas para que lo envíes a learntouseai@gmail.com.\n\nAl aceptar declaras que tienes derecho a ceder este material y el permiso de las personas que aparecen o de sus representantes legales, y aceptas el acuerdo de aportación de datos (DATA_CONTRIBUTION.md).\n\n¿Aceptas y preparas el paquete?");
        if (!ok) return;
        toast("Preparando el paquete anónimo…", 8000);
        try {
          const r = await api(`/api/matches/${encodeURIComponent(id)}/share`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ accepted: true }) });
          toast(`Paquete guardado en Descargas: ${r.name}. Envíalo a learntouseai@gmail.com`, 9000);
        } catch (err) { toast(`No se pudo preparar: ${err.message}`, 6000); }
        return;
      }
      if (ev.target.dataset.act === "numbers") {
        openMenu?.remove(); openMenu = null;
        const st = await api("/api/models").catch(() => null);
        const reader = st?.items?.find((i) => i.id === "dorsales");
        if (reader && !reader.ok) {
          if (!confirm("Para leer dorsales hace falta descargar el lector (2,9 GB, una sola vez). ¿Descargarlo ahora?")) return;
          try { await api("/api/models/download/dorsales", { method: "POST" }); toast("Descargando el lector de dorsales; cuando termine, vuelve a pulsar «Leer dorsales»", 8000); }
          catch (e) { toast(e.message, 6000); }
          modelsBanner(); return;
        }
        try {
          await api(`/api/matches/${encodeURIComponent(id)}/numbers`, { method: "POST" });
          toast("Leyendo dorsales en segundo plano (hasta 45 min). Los nombres saldrán al terminar.", 6000);
        } catch (err) { toast(`No se pudo empezar: ${err.message}`, 6000); }
        refresh();
        return;
      }
      if (ev.target.dataset.act === "result") {
        const m = matches.find((x) => x.id === id);
        const cur = m.result ? `${m.result.A}-${m.result.B}` : "";
        const ans = prompt(`Resultado final (${teamInfo(m, "A").name} - ${teamInfo(m, "B").name}), p. ej. 2-1. Vacío para quitarlo:`, cur);
        if (ans == null) return;
        const mm = ans.trim().match(/^(\d{1,2})\s*[-–:]\s*(\d{1,2})$/);
        if (ans.trim() && !mm) { toast("Escribe el resultado como 2-1"); return; }
        const result = mm ? { A: +mm[1], B: +mm[2] } : null;
        try {
          await api(`/api/matches/${encodeURIComponent(id)}`, { method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ result }) });
          toast(result ? "Resultado guardado" : "Resultado quitado");
        } catch (err) { toast(err.message); }
        openMenu?.remove(); openMenu = null;
        refresh();
        return;
      }
      if (ev.target.dataset.act === "delete") {
        const m = matches.find((x) => x.id === id);
        const name = `${teamInfo(m, "A").name} – ${teamInfo(m, "B").name}`;
        if (!confirm(`¿Borrar el partido «${name}»?\n\nSe eliminan el vídeo y todos sus datos. No se puede deshacer. La ficha sigue hasta 14 días en las copias de seguridad de este Mac.`)) return;
        try { await api(`/api/matches/${encodeURIComponent(id)}`, { method: "DELETE" }); Notas.olvidar(id); toast("Partido borrado"); }
        catch (err) { toast(err.message); }
        openMenu?.remove(); openMenu = null;
        refresh();
      }
    };
  }
});

// ---------- subida ----------
const modal = $("uploadModal"), form = $("uploadForm"), fileInput = $("file"), drop = $("drop");
let chosen = null, uploading = null;

let volver = null;                                         // al cerrar, el teclado sigue donde estaba
function openUpload() {
  volver = document.activeElement;
  modal.hidden = false;
  if (!$("fDate").value) $("fDate").value = new Date().toISOString().slice(0, 10);
  setTimeout(() => $("fTeamA").focus(), 50);
}
function closeUpload() {
  if (uploading && !confirm("La subida está en curso. ¿Cancelarla?")) return;
  uploading?.abort(); uploading = null;
  modal.hidden = true; form.reset(); chooseFile(null);
  $("upProgress").hidden = true;
  volver?.focus?.(); volver = null;
}
// con el formulario abierto, el tabulador no se va a la página de detrás
modal.addEventListener("keydown", (e) => {
  if (e.key !== "Tab") return;
  const f = [...modal.querySelectorAll("button, input, select, textarea, a[href], summary")].filter((x) => !x.disabled && x.offsetParent), a = document.activeElement;
  const ini = f[0], fin = f[f.length - 1];
  if (e.shiftKey && a === ini) { e.preventDefault(); fin.focus(); } else if (!e.shiftKey && a === fin) { e.preventDefault(); ini.focus(); }
});
const SUBIR = $("upSubmit").textContent;
let trozos = [];                                            // un partido en varios vídeos: en el orden en que se unirán
// por nombre («parte 2» antes que «parte 10»). GoPro pone delante el trozo y detrás la grabación: GX010013 va después de GX020012
function ordenar(list) {
  const clave = (n) => n.replace(/^(G[HXLS])(\d\d)(\d{4})/i, "$1$3$2");
  return list.sort((a, b) => clave(a.name).localeCompare(clave(b.name), undefined, { numeric: true }));
}
function chooseFiles(list) {
  trozos = ordenar([...list]);
  if (trozos.length > 1 && trozos.some((f) => /\.pizarra$/i.test(f.name))) { toast("Los partidos exportados se importan de uno en uno.", 6000); trozos = [trozos.find((f) => /\.pizarra$/i.test(f.name))]; }
  if (trozos.length > 12) { toast("Como mucho, 12 vídeos por partido.", 6000); trozos = trozos.slice(0, 12); }
  chooseFile(trozos[0] || null);
  $("fSecond").value = trozos.length === 2 ? "2" : "0";
}
function pintarPartes() {
  $("partes").hidden = trozos.length < 2;
  if (trozos.length < 2) return;
  const antes = $("fSecond").value;
  $("partesLista").innerHTML = trozos.map((f, i) => `<li><span data-no-i18n>${esc(f.name)}</span><small class="muted">${fmt(f.size / 1e6, 0)} MB</small>
    <button type="button" class="icon-btn" data-sube="${i}" ${i ? "" : "disabled"} aria-label="Mover antes">↑</button></li>`).join("");
  $("fSecond").innerHTML = `<option value="0">No lo sé, o solo hay una parte</option>` + trozos.slice(1).map((f, i) => `<option value="${i + 2}">${i + 2} · ${esc(f.name)}</option>`).join("");
  $("fSecond").value = antes || "0";
}
function chooseFile(f) {
  chosen = f; if (!f || trozos[0] !== f) trozos = f ? [f] : [];
  pintarPartes();
  drop.classList.toggle("has-file", !!f);
  $("dropTitle").textContent = !f ? "Arrastra el vídeo aquí o haz clic para elegirlo" : trozos.length > 1 ? `${trozos.length} vídeos del mismo partido` : f.name;
  $("dropSub").textContent = f ? `${fmt(trozos.reduce((s, x) => s + x.size, 0) / 1e6, 0)} MB` : "MP4, MOV, MKV… También un partido exportado (.pizarra).";
  validate();
}
const esPaquete = () => /\.pizarra$/i.test(chosen?.name || "");
function validate() {
  const p = esPaquete();                                   // el partido exportado ya trae equipos, fecha y análisis
  form.classList.toggle("importar", p); $("upSubmit").textContent = p ? "Importar partido" : SUBIR;
  ["fTeamA", "fTeamB"].forEach((k) => ($(k).required = !p));
  if (p) { $("upSubmit").disabled = !!uploading; return; }
  $("upSubmit").disabled = !(chosen && $("fTeamA").value.trim() && $("fTeamB").value.trim() && $("fPermission").checked) || !!uploading;
}
$("fPermission").onchange = validate;

$("uploadBtn").onclick = openUpload;
modal.addEventListener("click", (e) => { if (e.target === modal || e.target.closest("[data-close]")) closeUpload(); });
document.addEventListener("keydown", (e) => { if (e.key !== "Escape") return;
  if (openMenu) { const b = openMenu.parentElement?.querySelector("[data-menu]"); openMenu.remove(); openMenu = null; b?.focus(); return; }
  if (!modal.hidden) closeUpload();
});
fileInput.onchange = () => chooseFiles(fileInput.files);
$("partesLista").onclick = (e) => {
  const b = e.target.closest("[data-sube]"); if (!b) return;
  const i = +b.dataset.sube; [trozos[i - 1], trozos[i]] = [trozos[i], trozos[i - 1]];
  chosen = trozos[0]; pintarPartes();
};
["dragenter", "dragover"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", (e) => { if (e.dataTransfer.files.length) chooseFiles(e.dataTransfer.files); });
form.addEventListener("input", validate);
// medidas típicas de cada formato como sugerencia (el club debería poner las reales)
const TYPICAL = { f11: [105, 68], f8: [68, 48], f7: [60, 40], sala: [40, 20] };
$("fFormat").onchange = () => { const [l, w] = TYPICAL[$("fFormat").value]; $("fLength").placeholder = l; $("fWidth").placeholder = w; };

form.onsubmit = (e) => {
  e.preventDefault();
  if (!chosen) return;
  const p = new URLSearchParams({
    filename: chosen.name, teamA: $("fTeamA").value, teamB: $("fTeamB").value,
    colorA: $("fColorA").value, colorB: $("fColorB").value,
    our: form.querySelector("input[name=our]:checked").value,
    competition: $("fCompetition").value, matchday: $("fMatchday").value, date: $("fDate").value, venue: $("fVenue").value,
    credit: $("fCredit").value, permission: $("fPermission").checked ? "1" : "",
    title: `${$("fTeamA").value} – ${$("fTeamB").value}`,
    format: $("fFormat").value, age_group: $("fAge").value, length: $("fLength").value, width: $("fWidth").value,
  });
  if (trozos.length > 1) {
    p.delete("filename"); trozos.forEach((f) => p.append("filename", f.name));
    p.set("sizes", trozos.map((f) => f.size).join(",")); p.set("second", $("fSecond").value);
  }
  const xhr = new XMLHttpRequest(), paquete = esPaquete();
  uploading = xhr;
  validate();
  $("upProgress").hidden = false;
  xhr.upload.onprogress = (ev) => {
    if (!ev.lengthComputable) return;
    const pct = (100 * ev.loaded) / ev.total;
    $("upBar").style.width = `${pct}%`;
    $("upText").textContent = `Subiendo… ${fmt(pct)} % (${fmt(ev.loaded / 1e6)} de ${fmt(ev.total / 1e6)} MB)`;
  };
  xhr.upload.onload = () => { if (paquete) $("upText").textContent = "Comprobando el partido…"; };
  xhr.onload = () => {
    uploading = null;
    if (xhr.status === 201) { closeUpload(); toast(paquete ? "Partido importado, con su análisis y sus notas." : "Partido subido. El análisis ha empezado: deja el ordenador enchufado y con la tapa abierta. Si se corta, seguirá donde estaba.", 9000); refresh(); }
    else { $("upText").textContent = `Error: ${xhr.responseText || xhr.statusText}`; validate(); }
  };
  xhr.onerror = () => { uploading = null; $("upText").textContent = "Error de conexión al subir el vídeo."; validate(); };
  xhr.open("POST", paquete ? "/api/paquete" : `/api/matches?${p}`);
  xhr.setRequestHeader("Content-Type", "application/octet-stream");
  xhr.send(trozos.length > 1 ? new Blob(trozos) : chosen);   // seguidos, sin cargarlos en memoria
};

$("diagBtn").onclick = async () => {
  let txt; try { txt = (await api("/api/diagnostico")).text; } catch (e) { toast(`No se pudo preparar el diagnóstico: ${e.message}`, 5000); return; }
  if (await copyText(txt)) toast("Diagnóstico copiado. Pégalo en el correo en el que pides ayuda.", 6000);
  else prompt("Copia este texto:", txt);
};

// ---------- filtros ----------
$("search").addEventListener("input", render);
document.querySelectorAll("[data-status]").forEach((b) => (b.onclick = () => {
  statusFilter = b.dataset.status; marcarFiltro(); render();
}));

refresh();

// sin los modelos no se puede analizar: botón para descargarlos con un clic (desde GitHub), con progreso
async function modelsBanner() {
  let st; try { st = await api("/api/models"); } catch { return; }
  let box = document.getElementById("modelsBox");
  const dl = st.download || {};
  if (st.ok && !dl.running && !dl.error) { box?.remove(); return; }
  if (!box) {
    box = document.createElement("div"); box.id = "modelsBox";
    box.style.cssText = "margin:0 0 16px;padding:14px 16px;border:1px solid #7f1d1d;background:#2a1414;border-radius:12px;line-height:1.5;display:flex;gap:14px;align-items:center;flex-wrap:wrap";
    (document.querySelector("main") || document.body).prepend(box);
  }
  if (dl.running) {
    const pct = dl.total ? Math.round(100 * dl.done / dl.total) : 0;
    box.innerHTML = `<span style="flex:1"><b>${dl.group === "dorsales" ? "Descargando el lector de dorsales…" : "Descargando los modelos de análisis…"}</b> ${pct} % (${(dl.done / 1e9).toFixed(2)} de ${(dl.total / 1e9).toFixed(2)} GB). Puedes seguir usando el Mac.</span>`;
    setTimeout(modelsBanner, 1500); return;
  }
  box.innerHTML = `<span style="flex:1"><b>Falta un paso: descargar los modelos de análisis</b> (1 GB, una sola vez). ${dl.error ? `<br><span style="color:#fca5a5">${esc(dl.error)}</span>` : ""}</span>
    <button class="btn primary sm" id="modelsDl">Descargar modelos</button>`;
  document.getElementById("modelsDl").onclick = async () => {
    try { await api("/api/models/download/analisis", { method: "POST" }); } catch (e) { toast(e.message); }
    modelsBanner();
  };
}
modelsBanner();

// Evaluación federada (experimental): probar los modelos candidatos con los puntos que el entrenador marcó a mano
// en «Calibrar», en este Mac, y enviar solo el resultado (tools/federated_eval.py)
(function federatedBox() {
  const foot = document.querySelector(".library-footer") || document.body;
  const b = document.createElement("button");
  b.className = "btn ghost sm"; b.style.marginLeft = "12px";
  b.textContent = "Experimental: probar modelos con mis puntos marcados";
  b.title = "Compara el modelo actual con los candidatos usando los puntos que marcaste en «Calibrar». Solo se envía el resultado (números), si quieres.";
  foot.appendChild(b);
  b.onclick = async () => {
    b.disabled = true; toast("Probando los modelos con tus puntos marcados (puede tardar unos minutos)…", 8000);
    let r;
    try { r = await api("/api/federated", { method: "POST" }); } catch (e) { toast(e.message, 6000); b.disabled = false; return; }
    b.disabled = false;
    if (!r.exam?.frames) { toast("Primero marca puntos del campo en «Calibrar» de algún partido: son el examen de los modelos.", 8000); return; }
    const dlg = document.createElement("dialog");
    dlg.style.cssText = "max-width:640px;border:1px solid #2c3a31;border-radius:12px;background:#141a17;color:#e8efe9;padding:18px";
    const rows = Object.entries(r.results).map(([k, v]) => `<tr><td>${esc(k)}</td><td>${v.frames - v.no_calibration} de ${v.frames}</td><td>${v.median_error_m ?? "—"}</td><td>${Math.round(100 * v.under_1m)} %</td><td>${Math.round(100 * v.under_2m)} %</td></tr>`).join("");
    dlg.innerHTML = `<h3 style="margin:0 0 6px">Resultado de la prueba</h3>
      <p class="small muted">${r.exam.frames} fotogramas con puntos marcados en ${r.exam.matches} partidos. Error = distancia en metros entre lo que calcula cada modelo y tus puntos.</p>
      <table style="width:100%;font-size:13px;border-collapse:collapse"><tr><th align="left">Modelo</th><th>Calibra</th><th>Error mediano (m)</th><th>&lt; 1 m</th><th>&lt; 2 m</th></tr>${rows}</table>
      <p class="small muted">Si lo envías, solo viajan estos números (sin imágenes, vídeo ni nombres). Sirven para elegir qué modelo entra en la próxima versión.</p>
      <div style="display:flex;gap:8px;justify-content:flex-end"><button class="btn ghost sm" data-x>Cerrar</button><button class="btn primary sm" data-send>Enviar resultado anónimo</button></div>`;
    document.body.appendChild(dlg); dlg.showModal();
    dlg.querySelector("[data-x]").onclick = () => dlg.remove();
    dlg.querySelector("[data-send]").onclick = async () => {
      try {
        const s = await api("/api/report/send", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(r) });
        if (s.sent) toast("Resultado enviado. ¡Gracias!", 5000);
        else if (s.mailto) { if (window.pywebview?.api?.open_external) window.pywebview.api.open_external(s.mailto); else location.href = s.mailto; toast("Se ha abierto el correo con el resultado: pulsa Enviar. ¡Gracias!", 8000); }
        else toast(`Resultado guardado en Descargas (${s.file}). Envíalo al correo de contacto de Pizarra (README). ¡Gracias!`, 9000);
      } catch (e) { toast(e.message, 6000); }
      dlg.remove();
    };
  };
})();

// versión de Pizarra y enlace a las novedades (CHANGELOG.md)
fetch("/api/version").then((r) => r.json()).then((v) => {
  const foot = document.querySelector(".library-footer");
  if (v.avisos?.length) toast(v.avisos.join(" "), 12000);
  if (!foot || !v.version || foot.querySelector(".app-version")) return;
  foot.insertAdjacentHTML("beforeend", ` · <span class="app-version">Pizarra ${esc(v.version)}</span> · <a href="https://github.com/aulafy/pizarra-app-mac/blob/main/CHANGELOG.md" target="_blank" rel="noopener">Novedades</a>`);
}).catch(() => {});

