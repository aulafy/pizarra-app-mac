"use strict";

let matches = [];
let statusFilter = "all";
let pollTimer = null;
let openMenu = null;

renderTopbar("library");
const PUBLIC = window.PIZARRA_EDITION === "public";   // copia pública: sin páginas experimentales ni datos de ESPN
document.getElementById("navExtra").innerHTML = `<a class="active" href="index.html">Partidos</a>${PUBLIC ? "" : `<a href="previa.html">Previa</a>`}`;


const STAGE_TEXT = {
  transcode: "Convirtiendo vídeo", teams: "Identificando equipos", analysis: "Buscando jugadores y balón en el vídeo",
  post: "Analizando", export: "Preparando informe", numbers: "Leyendo dorsales",
};

function statusBadge(m) {
  if (m.status === "ready" && m.calib_quality === "mala") return `<span class="badge err" title="Las líneas del campo no coinciden: calibra el campo">Revisar calibración</span>`;
  if (m.status === "ready" && m.calib_quality === "dudosa") return `<span class="badge run" title="La calibración puede no ser precisa">Calibración dudosa</span>`;
  if (m.status === "ready") return m.demo ? `<span class="badge demo">Demostración</span>` : `<span class="badge ok">Listo</span>`;
  if (m.status === "error") return `<span class="badge err">Error</span>`;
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
      ${ready && m.possession ? `<span class="pct">${fmt(m.possession[t.key] ?? 0)} %</span>` : ""}</div>`;
  let bottom;
  if (ready) {
    bottom = `<div class="mini-poss" title="Posesión estimada"><i style="width:${pa ?? 50}%;background:${A.color}"></i><i style="width:${pb ?? 50}%;background:${B.color}"></i></div>
      <div class="match-actions">
        <a class="btn primary sm" href="partido.html?id=${encodeURIComponent(m.id)}">Abrir análisis</a>
        <a class="btn sm" href="informe.html?id=${encodeURIComponent(m.id)}">Informe</a>
        ${m.demo ? "" : `<div class="more"><button class="icon-btn" style="width:28px;height:28px" data-menu="${esc(m.id)}" aria-label="Más opciones"><svg class="icon" viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" aria-hidden="true"><path d="M5 10h.01M10 10h.01M15 10h.01" stroke-width="2.5"/></svg></button></div>`}
      </div>`;
  } else if (m.status === "error") {
    bottom = `<div class="err-text">${esc(m.error || "Error desconocido")}</div>
      <div class="match-actions">${m.needs_calibration ? `<a class="btn sm primary" href="calibrar.html?id=${encodeURIComponent(m.id)}">Calibrar el campo</a>` : ""}<div class="more" style="flex:none"><button class="btn sm" data-menu="${esc(m.id)}">Opciones</button></div></div>`;
  } else {
    bottom = `<div class="progress"><div class="bar"><i style="width:${100 * (m.progress || 0)}%"></i></div>
      <span class="small muted">${m.status === "queued" ? "Esperando turno…" : `${esc(m.step || STAGE_TEXT[m.stage] || "Procesando")}…`}</span></div>`;
  }
  return `<article class="card match">
    <a class="thumb" ${ready ? `href="partido.html?id=${encodeURIComponent(m.id)}" style="background-image:url('data/${encodeURIComponent(m.id)}.jpg')"` : ""}>
      ${ready ? "" : `<div class="placeholder"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><rect x="3" y="5" width="18" height="14" rx="2"/><path d="M10 9l5 3-5 3z"/></svg></div>`}
      ${m.seconds ? `<span class="dur">${mmss(m.seconds)}</span>` : ""}
    </a>
    <div class="match-body">
      <div class="match-status">${statusBadge(m)}${m.possession && ready ? '<span>Posesión estimada</span>' : ""}</div>
      <div class="match-meta">${metaBits.join('<span class="dot">·</span>') || '<span>Sin datos del partido</span>'}</div>
      <div class="vs">${teamRow(A)}${teamRow(B)}</div>
      ${m.credit ? `<div class="credit">${esc(m.credit)}</div>` : ""}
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

function render() {
  const q = $("search").value.trim().toLowerCase();
  const list = matches.filter((m) => {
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
  if (matches.length && !list.length) $("groups").innerHTML = `<div class="empty-state"><h2>No hay partidos con estos filtros</h2><p class="muted">Prueba otra búsqueda o cambia el estado seleccionado.</p></div>`;
  const real = matches.filter((m) => !m.demo);
  $("heroSub").textContent = real.length
    ? `${real.length} ${real.length === 1 ? "partido subido" : "partidos subidos"}. Sube el vídeo de un partido y Pizarra calcula distancias, sprints, posesión, pases y la forma de cada equipo.`
    : "Sube el vídeo de un partido y Pizarra calcula distancias, sprints, posesión, pases y la forma de cada equipo.";
}

async function refresh() {
  matches = await api("/api/matches");
  render();
  const busy = matches.some((m) => m.status === "queued" || m.status === "processing");
  clearTimeout(pollTimer);
  if (busy) pollTimer = setTimeout(refresh, 3000);
}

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
      <button data-act="calibrate">Calibrar campo</button><button data-act="delete" class="danger">Borrar partido…</button>`;
    btn.parentElement.appendChild(menu);
    openMenu = menu;
    menu.onclick = async (ev) => {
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
        if (!confirm(`¿Borrar el partido «${name}»?\n\nSe eliminan el vídeo y todos sus datos. No se puede deshacer.`)) return;
        try { await api(`/api/matches/${encodeURIComponent(id)}`, { method: "DELETE" }); toast("Partido borrado"); }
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

function openUpload() {
  modal.hidden = false;
  if (!$("fDate").value) $("fDate").value = new Date().toISOString().slice(0, 10);
  setTimeout(() => $("fTeamA").focus(), 50);
}
function closeUpload() {
  if (uploading && !confirm("La subida está en curso. ¿Cancelarla?")) return;
  uploading?.abort(); uploading = null;
  modal.hidden = true; form.reset(); chooseFile(null);
  $("upProgress").hidden = true;
}
function chooseFile(f) {
  chosen = f;
  drop.classList.toggle("has-file", !!f);
  $("dropTitle").textContent = f ? f.name : "Arrastra el vídeo aquí o haz clic para elegirlo";
  $("dropSub").textContent = f ? `${fmt(f.size / 1e6, 0)} MB` : "MP4, MOV, MKV… Se convierte automáticamente.";
  validate();
}
function validate() { $("upSubmit").disabled = !(chosen && $("fTeamA").value.trim() && $("fTeamB").value.trim()) || !!uploading; }

$("uploadBtn").onclick = openUpload;
modal.addEventListener("click", (e) => { if (e.target === modal || e.target.closest("[data-close]")) closeUpload(); });
document.addEventListener("keydown", (e) => { if (e.key === "Escape" && !modal.hidden) closeUpload(); });
fileInput.onchange = () => chooseFile(fileInput.files[0] || null);
["dragenter", "dragover"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", (e) => { const f = e.dataTransfer.files[0]; if (f) chooseFile(f); });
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
    credit: $("fCredit").value,
    title: `${$("fTeamA").value} – ${$("fTeamB").value}`,
    format: $("fFormat").value, age_group: $("fAge").value, length: $("fLength").value, width: $("fWidth").value,
  });
  const xhr = new XMLHttpRequest();
  uploading = xhr;
  validate();
  $("upProgress").hidden = false;
  xhr.upload.onprogress = (ev) => {
    if (!ev.lengthComputable) return;
    const pct = (100 * ev.loaded) / ev.total;
    $("upBar").style.width = `${pct}%`;
    $("upText").textContent = `Subiendo… ${fmt(pct)} % (${fmt(ev.loaded / 1e6)} de ${fmt(ev.total / 1e6)} MB)`;
  };
  xhr.onload = () => {
    uploading = null;
    if (xhr.status === 201) { closeUpload(); toast("Partido subido. El análisis ha empezado."); refresh(); }
    else { $("upText").textContent = `Error: ${xhr.responseText || xhr.statusText}`; validate(); }
  };
  xhr.onerror = () => { uploading = null; $("upText").textContent = "Error de conexión al subir el vídeo."; validate(); };
  xhr.open("POST", `/api/matches?${p}`);
  xhr.setRequestHeader("Content-Type", "application/octet-stream");
  xhr.send(chosen);
};

// ---------- filtros ----------
$("search").addEventListener("input", render);
document.querySelectorAll("[data-status]").forEach((b) => (b.onclick = () => {
  document.querySelectorAll("[data-status]").forEach((x) => x.classList.toggle("active", x === b));
  statusFilter = b.dataset.status; render();
}));

refresh().catch((e) => { $("groups").innerHTML = `<p class="err-text">No se pudo cargar la lista de partidos: ${esc(e.message)}</p>`; });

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
  if (!foot || !v.version || foot.querySelector(".app-version")) return;
  foot.insertAdjacentHTML("beforeend", ` · <span class="app-version">Pizarra ${esc(v.version)}</span> · <a href="https://github.com/aulafy/pizarra-app-mac/blob/main/CHANGELOG.md" target="_blank" rel="noopener">Novedades</a>`);
}).catch(() => {});

