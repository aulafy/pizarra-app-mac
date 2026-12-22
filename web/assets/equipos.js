"use strict";
/* Cada corrección guarda un recuadro de referencia (track_roles_ref) para sobrevivir a un nuevo análisis.
   Revisar el equipo de cada tramo largo (y marcar porteros, árbitros y falsas detecciones). Guarda en
   match.track_roles = {etiqueta: "A"|"B"|"GK"|"REF"|"X"}; sirve de datos de entrenamiento y de corrección. */
function confirmar(match, d) {
  const b = $("teamsOk"), doubtful = d.meta.team_relabel?.agree < 0.5, alike = d.meta.team_split?.parecidas;
  if (!doubtful && !alike) return;
  const pinta = () => { b.textContent = match.teams_checked ? "Equipos confirmados" : "Los equipos están bien"; b.classList.toggle("primary", !match.teams_checked);
    $("teamsNote").textContent = match.teams_checked ? "La posesión y las cifras por equipo se enseñan con lo que has revisado."
      : !doubtful ? "Las dos equipaciones se parecen mucho en este vídeo. Corrige los que estén mal y confírmalo para quitar el aviso."
      : "En este vídeo las equipaciones se distinguen mal, así que la posesión está oculta. Corrige los que estén mal y confírmalo para verla."; };
  $("teamsCheck").hidden = false; pinta();
  b.onclick = async () => {
    b.disabled = true;
    try {
      const m = await api(`/api/matches/${encodeURIComponent(id)}`, { method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ teams_checked: !match.teams_checked }) });
      match.teams_checked = m.teams_checked; pinta();
    } catch (e) { toast(`No se pudo guardar: ${e.message}`, 5000); }
    b.disabled = false;
  };
}
const ORDER = ["A", "B", "GK", "REF", "X"];
const id = qs("id");
(async function init() {
  const match = await api(`/api/matches/${encodeURIComponent(id)}`);
  const d = await api(`data/${encodeURIComponent(id)}.json`);
  const A = teamInfo(match, "A"), B = teamInfo(match, "B");
  const NAME = { A: A.name, B: B.name, GK: "Portero", REF: "Árbitro", X: "No es jugador" };
  document.documentElement.style.setProperty("--ea", A.ui); document.documentElement.style.setProperty("--eb", B.ui);   // el marco, del color de cada equipo
  $("nA").textContent = A.name; $("nB").textContent = B.name;
  $("legend").innerHTML = ORDER.map((k) => `<span class="card2 r-${k}" style="padding:2px 8px">${esc(NAME[k])}</span>`).join("");
  renderTopbar("match", [{ text: "Partidos", href: "index.html" }, { text: `${A.name} – ${B.name}`, href: `partido.html?id=${encodeURIComponent(id)}` }, { text: "Revisar equipos" }]);

  matchNav(id, "equipos");
  confirmar(match, d);
  const fps = d.meta.fps, minN = 10 * fps;
  const saved = { ...(match.track_roles || {}) }, refs = { ...(match.track_roles_ref || {}) };
  const auto = (t) => (t.role === "referee" ? "REF" : t.role === "goalkeeper" ? "GK" : t.team === "B" ? "B" : t.team === "A" ? "A" : "X");
  // un recuadro típico y grande, no el mayor de todos: el mayor suele ser un salto del seguimiento (una línea del campo, dos jugadores juntos)
  const todos = new Map();
  d.tracks.forEach((t, i) => { if ((t.n || 0) >= minN) todos.set(i, []); });
  const frames = Object.keys(d.boxes).map(Number).sort((a, b) => a - b);
  for (const f of frames) for (const b of d.boxes[f]) todos.get(b[0])?.push({ f, h: b[4] - b[2], b });
  const deCuerpo = ({ h, b: [, x1, y1, x2, y2] }) => h > 0 && (x2 - x1) / h > 0.22 && (x2 - x1) / h < 0.7
    && x1 > 4 && y1 > 4 && x2 < d.meta.width - 4 && y2 < d.meta.height - 4;                      // entero y con forma de persona de pie
  const pick = new Map();
  for (const [i, l] of todos) {
    const c = l.filter(deCuerpo), m = (c.length >= 5 ? c : l).sort((p, q) => p.h - q.h);
    if (m.length) pick.set(i, m[Math.floor(m.length * 0.85)]);
  }
  const items = [...pick.entries()]
    // agrupados por equipo detectado: dentro de cada bloque, una camiseta de otro color salta a la vista
    .sort((x, y) => ORDER.indexOf(auto(d.tracks[x[0]])) - ORDER.indexOf(auto(d.tracks[y[0]])) || (d.tracks[y[0]].n || 0) - (d.tracks[x[0]].n || 0));
  const grid = $("grid"); grid.innerHTML = "";
  const v = document.createElement("video"); v.muted = true; v.src = `data/${encodeURIComponent(id)}.mp4`;
  await new Promise((r, mal) => { v.addEventListener("loadeddata", r, { once: true }); v.addEventListener("error", () => mal(new Error("vídeo no disponible")), { once: true }); });
  const sx = v.videoWidth / d.meta.width, sy = v.videoHeight / d.meta.height;
  let timer = null, pendiente = false;
  const manda = (extra) => api(`/api/matches/${encodeURIComponent(id)}`, { method: "PUT", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ track_roles: saved, track_roles_ref: refs }), ...extra });
  const guarda = async () => {
    pendiente = false;
    try { await manda(); }
    catch (e) {                                            // no se pierde nada: se reintenta hasta que entre
      pendiente = true; toast(e.caida ? "Pizarra no responde. Tus cambios se guardarán en cuanto vuelva; no cierres esta página." : `No se pudo guardar: ${e.message}`, 5000);
      clearTimeout(timer); timer = setTimeout(guarda, 5000);
    }
  };
  const save = () => { pendiente = true; clearTimeout(timer); timer = setTimeout(guarda, 600); };
  addEventListener("pagehide", () => { if (pendiente) manda({ keepalive: true }).catch(() => {}); });   // el último clic, antes de irse
  const col = [];
  for (const [i, { f, b }] of items) {
    const t = d.tracks[i], el = document.createElement("button"); el.type = "button";
    const draw = () => {
      const r = saved[t.label] || auto(t);
      el.className = `card2 r-${r}${saved[t.label] && saved[t.label] !== auto(t) ? " changed" : ""}`;
      el.querySelector("span.pie").innerHTML = `<span>${esc(nameOf ? nameOf(t) : t.label)}</span><b>${esc(NAME[r])}</b>`;
    };
    el.innerHTML = `<canvas width="110" height="200" aria-hidden="true"></canvas><span class="pie"></span>`;
    grid.appendChild(el); draw();
    el.onclick = () => { const r = saved[t.label] || auto(t); saved[t.label] = ORDER[(ORDER.indexOf(r) + 1) % ORDER.length]; refs[t.label] = [f, ...b.slice(1, 5).map((x) => Math.round(x))]; draw(); save(); };
    await new Promise((r) => { v.addEventListener("seeked", r, { once: true }); v.currentTime = (f + 0.5) / fps; });
    const x1 = b[1] * sx, y1 = b[2] * sy, w = (b[3] - b[1]) * sx, h = (b[4] - b[2]) * sy, pad = 0.15 * w;
    el.querySelector("canvas").getContext("2d").drawImage(v, x1 - pad, y1 - pad, w + 2 * pad, h + 2 * pad, 0, 0, 110, 200);
    col.push({ el, label: t.label, team: auto(t), c: pecho(el.querySelector("canvas")) });
  }
  // propuestas del clasificador del partido (tools/pista_equipos.sh) si existen; si no, la pista por color
  const pista = await fetch(`data/${encodeURIComponent(id)}_pista_equipos.json`).then((r) => (r.ok ? r.json() : null)).catch(() => null);
  if (pista) marcarPista(col, pista, NAME); else marcarDudosos(col);
})().catch((e) => noAbre(e));

// Pista (no cambia nada): color medio del pecho sin césped; si está más cerca del color típico del otro equipo,
// se marca «¿?» para que el entrenador lo mire primero.
function pecho(cv) {
  const px = cv.getContext("2d").getImageData(35, 50, 40, 60).data; let r = 0, g = 0, b = 0, n = 0;
  for (let k = 0; k < px.length; k += 4) {
    const R = px[k], G = px[k + 1], B = px[k + 2];
    if (G > R + 12 && G > B + 12) continue;            // césped
    r += R; g += G; b += B; n++;
  }
  return n > 200 ? [r / n, g / n, b / n] : null;
}
function marcarDudosos(col) {
  const med = (a) => [0, 1, 2].map((i) => { const v = a.map((x) => x[i]).sort((p, q) => p - q); return v[v.length >> 1]; });
  const C = {};
  for (const k of ["A", "B"]) { const a = col.filter((x) => x.team === k && x.c).map((x) => x.c); if (a.length >= 4) C[k] = med(a); }
  if (!C.A || !C.B) return;
  const dist = (p, q) => Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]);
  if (dist(C.A, C.B) < 60) return;                      // camisetas parecidas: la pista no sirve
  let n = 0;
  for (const x of col) {
    if (!x.c || (x.team !== "A" && x.team !== "B")) continue;
    const o = x.team === "A" ? "B" : "A";
    if (dist(x.c, C[o]) + 25 < dist(x.c, C[x.team])) {
      const s = document.createElement("i"); s.className = "dudoso"; s.textContent = "¿?";
      s.title = "El color de la camiseta se parece más al del otro equipo: revísalo"; x.el.appendChild(s); n++;
    }
  }
  if (n) toast(n === 1 ? `${n} jugador marcado con ¿? : su camiseta se parece más a la del otro equipo` : `${n} jugadores marcados con ¿? : su camiseta se parece más a la del otro equipo`);
}
function marcarPista(col, pista, NAME) {
  let n = 0;
  for (const x of col) {
    const q = pista[x.label];
    if (!q || q.de !== x.team) continue;                  // ya corregido o cambiado desde que se calculó
    const s = document.createElement("i"); s.className = "dudoso"; s.textContent = `¿${NAME[q.a]}?`;
    s.title = "Por lo que se parece a los demás jugadores del partido, podría ser esto: revísalo"; x.el.appendChild(s); n++;
  }
  if (n) toast(`${n} jugadores con una propuesta ¿…?: revísalos primero`);
}
function nameOf(t) { return nombreGlobal(t) || t.label; }
