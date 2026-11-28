"use strict";
/* Calibración manual del campo: el usuario marca puntos conocidos en algunos fotogramas.
   El servidor propaga esa calibración a todo el vídeo con el movimiento de la cámara. */

const C = {
  id: qs("id"), match: null, data: null, fps: 25, n: 0, w: 1920, h: 1080,
  frame: 0, anchors: new Map(),   // frame -> [{id, x, y}]
  landmarks: [], lines: [], byId: {}, selected: null, selPoint: null, drag: null, dirty: false,
};
const video = $("video"), overlay = $("overlay"), plan = $("plan");

// ---------- utilidades ----------
const ptsOf = (f) => C.anchors.get(f) || [];
// Los clics sobre una línea se guardan como "ln_medio#2": la base es la línea y el sufijo, el número de clic
const base = (id) => id.split("#")[0];
const lmOf = (id) => C.byId[base(id)];
const labelOf = (id) => (id.includes("#") ? `${lmOf(id).name} · punto ${id.split("#")[1]}` : lmOf(id).name);
function frameH(f) {
  const pts = ptsOf(f);
  return homSolve(pts.map((p) => [[p.x, p.y], [lmOf(p.id).x, lmOf(p.id).y]]));  // imagen -> campo (null si faltan ecuaciones)
}
function currentHFromData(f) {
  const hs = C.data?.homs; if (!hs) return null;
  const H = hs.H[Math.round(f / hs.step)];
  return H || null;
}
function errors(f, H) {
  return ptsOf(f).map((p) => {
    const q = homApply(H, p.x, p.y), lm = lmOf(p.id);
    if (!q) return Infinity;
    return Math.hypot(Number.isNaN(lm.x) ? 0 : q[0] - lm.x, Number.isNaN(lm.y) ? 0 : q[1] - lm.y);
  });
}

// ---------- dibujo ----------
function drawOverlay() {
  const { ctx, w } = fitCanvas(overlay);
  ctx.clearRect(0, 0, overlay.width, overlay.height);
  const s = w / C.w;
  const H = frameH(C.frame);
  if (H) {
    const Hpi = homInv(H);
    if (Hpi) drawPitchOnImage(ctx, Hpi, s, { color: "rgba(159,232,112,.95)", width: 2, imgW: C.w, imgH: C.h });
  } else if ($("showCurrent").checked) {
    const Hc = currentHFromData(C.frame);
    const Hpi = Hc && homInv(Hc);
    if (Hpi) drawPitchOnImage(ctx, Hpi, s, { color: "rgba(255,255,255,.55)", width: 1.5, dash: [6, 5], imgW: C.w, imgH: C.h });
  }
  const errs = H ? errors(C.frame, H) : [];
  ptsOf(C.frame).forEach((p, i) => {
    const x = p.x * s, y = p.y * s, sel = C.selPoint === p.id;
    ctx.beginPath(); ctx.arc(x, y, sel ? 9 : 7, 0, Math.PI * 2);
    ctx.fillStyle = errs[i] > 1.5 ? "#f87171" : "#9fe870"; ctx.fill();
    ctx.lineWidth = 2; ctx.strokeStyle = "#0b0f0d"; ctx.stroke();
    if (sel) { ctx.beginPath(); ctx.arc(x, y, 14, 0, Math.PI * 2); ctx.strokeStyle = "#fff"; ctx.stroke(); }
    ctx.font = "600 12px -apple-system, sans-serif"; ctx.fillStyle = "#fff"; ctx.textAlign = "left"; ctx.textBaseline = "middle";
    ctx.strokeStyle = "rgba(0,0,0,.7)"; ctx.lineWidth = 3;
    ctx.strokeText(shortName(p.id), x + 12, y); ctx.fillText(shortName(p.id), x + 12, y);
  });
  $("hintPill").textContent = C.selected ? `Haz clic en la imagen: ${C.byId[C.selected].name}${C.byId[C.selected].line ? " (en cualquier sitio de la línea)" : ""}` : ptsOf(C.frame).length ? "Arrastra un punto para ajustarlo" : "Elige un punto o una línea en el plano →";
}

function shortName(id) {
  const n = labelOf(id);
  return n.length > 34 ? n.slice(0, 32) + "…" : n;
}

let planHits = [], lineHits = [];
function segDist(p, a, b) {
  const dx = b[0] - a[0], dy = b[1] - a[1], L2 = dx * dx + dy * dy || 1;
  const t = Math.max(0, Math.min(1, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / L2));
  return Math.hypot(p[0] - a[0] - t * dx, p[1] - a[1] - t * dy);
}
function drawPlan() {
  const { ctx, w, h } = fitCanvas(plan);
  const P = drawPitch(ctx, 0, 0, w, h);
  const placed = new Set(ptsOf(C.frame).map((p) => base(p.id)));
  const elsewhere = new Set([...C.anchors.entries()].filter(([f]) => f !== C.frame).flatMap(([, pts]) => pts.map((p) => base(p.id))));
  planHits = []; lineHits = [];
  // líneas conocidas: se pueden elegir y marcar en cualquier punto de su recorrido
  for (const ln of C.lines) {
    const a = P(...ln.seg[0]), b = P(...ln.seg[1]);
    const sel = C.selected === ln.id || (C.selPoint && base(C.selPoint) === ln.id);
    const col = sel ? "#fbbf24" : placed.has(ln.id) ? "#9fe870" : elsewhere.has(ln.id) ? "#60a5fa" : null;
    if (col) { ctx.save(); ctx.strokeStyle = col; ctx.lineWidth = sel ? 4 : 3; ctx.beginPath(); ctx.moveTo(...a); ctx.lineTo(...b); ctx.stroke(); ctx.restore(); }
    lineHits.push({ id: ln.id, a, b });
  }
  for (const lm of C.landmarks) {
    const [x, y] = P(lm.x, lm.y), sel = C.selected === lm.id || C.selPoint === lm.id;
    ctx.beginPath(); ctx.arc(x, y, sel ? 7 : 5, 0, Math.PI * 2);
    ctx.fillStyle = placed.has(lm.id) ? "#9fe870" : elsewhere.has(lm.id) ? "#60a5fa" : "rgba(255,255,255,.85)"; ctx.fill();
    ctx.lineWidth = sel ? 3 : 1.5; ctx.strokeStyle = sel ? "#fbbf24" : "rgba(0,0,0,.6)"; ctx.stroke();
    planHits.push({ id: lm.id, x, y });
  }
  const s = C.selected || C.selPoint;
  $("selName").innerHTML = s ? `<b>${esc(labelOf(s))}</b>` : "Haz clic en un punto o una línea del plano";
  // Cobertura: la calibración solo es buena cerca de los puntos marcados
  const all = [...placed, ...elsewhere].map((id) => C.byId[id]).filter(Boolean);
  const tips = [];
  if (all.length) {
    if (!all.some((p) => p.y > 45)) tips.push("ningún punto en la mitad cercana (banda de abajo, esquinas cercanas de las áreas)");
    if (!all.some((p) => p.x < 25 || p.x > 80)) tips.push("ningún punto en las áreas");
    if (!all.some((p) => p.y < 20)) tips.push("ningún punto en la mitad del fondo");
  }
  $("coverage").innerHTML = !all.length ? "" : tips.length
    ? `<span class="warn">Para que la calibración valga en todo el campo, faltan puntos: ${tips.join("; ")}.</span>`
    : `<span class="ok">Buena cobertura del campo.</span>`;
}

function drawSide() {
  const pts = ptsOf(C.frame), H = frameH(C.frame), errs = H ? errors(C.frame, H) : [];
  $("frameInfo").textContent = `· ${mmss(C.frame / C.fps)} (frame ${C.frame})`;
  $("pts").innerHTML = pts.length ? pts.map((p, i) => `<div class="pt ${C.selPoint === p.id ? "sel" : ""}" data-id="${p.id}">
      <span>${esc(labelOf(p.id))}</span>
      <span class="err ${errs[i] > 1.5 ? "bad" : ""}">${H ? `${fmt(errs[i], 1)} m` : ""}</span>
      <button data-del="${p.id}" title="Quitar" aria-label="Quitar punto"><svg class="icon" viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M5 5l10 10M15 5L5 15"/></svg></button></div>`).join("")
    : `<div class="empty">Ninguno todavía.</div>`;
  const q = $("quality");
  // cada punto aporta 2 ecuaciones y cada clic sobre una línea, 1; la homografía necesita 8
  const neq = pts.reduce((s, p) => s + (lmOf(p.id).line ? 1 : 2), 0);
  if (!H) { q.className = "quality"; q.textContent = pts.length ? "Aún no hay bastantes puntos para la vista previa de este fotograma (4 puntos, o menos si añades clics sobre líneas). Aun así, ya cuentan en el ajuste conjunto." : "Marca puntos o líneas que se vean en este fotograma."; }
  else {
    const maxe = Math.max(...errs);
    if (neq <= 8) { q.className = "quality warn"; q.textContent = "Con lo justo para calibrar, siempre encaja: añade 1–2 puntos más para comprobar que es correcto."; }
    else if (maxe <= 1.0) { q.className = "quality ok"; q.textContent = `Calibración coherente: error máximo ${fmt(maxe, 1)} m.`; }
    else { q.className = "quality warn"; q.textContent = `Hay un punto que no encaja (${fmt(maxe, 1)} m): revisa el marcado en rojo.`; }
  }
  const frames = [...C.anchors.keys()].filter((f) => ptsOf(f).length).sort((a, b) => a - b);
  const res = C.data?.calibration?.residual_m || {};
  $("anchors").innerHTML = frames.length ? frames.map((f) => {
    const r = res[String(f)];
    const tag = r == null ? "" : ` · <span style="color:${r > 1.5 ? "var(--warn)" : "var(--accent)"}">${fmt(r, 1)} m</span>`;
    return `<button data-frame="${f}" class="${f === C.frame ? "cur" : ""}" title="${r == null ? "Aún no aplicado" : "Error medio de sus puntos tras aplicar"}">${mmss(f / C.fps)}<em>${ptsOf(f).length} pts${tag}</em></button>`;
  }).join("") : `<div class="empty">Ninguno. Hacen falta al menos 4 puntos en total, que no estén todos en la misma línea.</div>`;
  $("anchorStrip").innerHTML = frames.map((f) => `<i class="${ptsOf(f).length < 4 ? "partial" : ""}" style="left:${(100 * f) / Math.max(1, C.n - 1)}%" data-frame="${f}" title="${mmss(f / C.fps)}"></i>`).join("");
  $("timeLabel").textContent = mmss(C.frame / C.fps);
  $("slider").value = C.frame;
}

function render() { drawOverlay(); drawPlan(); drawSide(); C.onRender?.(); }

// ---------- navegación ----------
function goto(f) {
  C.frame = Math.max(0, Math.min(C.n - 1, Math.round(f)));
  C.selPoint = null;
  video.currentTime = (C.frame + 0.5) / C.fps;
}
video.addEventListener("seeked", render);

// ---------- interacción ----------
function imgCoords(e) {
  const r = overlay.getBoundingClientRect();
  return [(e.clientX - r.left) * C.w / r.width, (e.clientY - r.top) * C.h / r.height];
}
overlay.addEventListener("pointerdown", (e) => {
  const [x, y] = imgCoords(e);
  const pts = ptsOf(C.frame);
  const near = pts.find((p) => Math.hypot(p.x - x, p.y - y) < 18 * C.w / overlay.getBoundingClientRect().width);
  if (near && !C.selected) { C.selPoint = near.id; C.drag = near; overlay.setPointerCapture(e.pointerId); render(); return; }
  if (!C.selected) { toast("Primero elige en el plano qué punto o línea vas a marcar"); return; }
  const px = Math.round(x * 10) / 10, py = Math.round(y * 10) / 10;
  if (C.byId[C.selected].line) {
    // en una línea se pueden marcar varios puntos; la línea sigue elegida para seguir marcando
    const used = pts.filter((p) => base(p.id) === C.selected).map((p) => +p.id.split("#")[1] || 0);
    const id = `${C.selected}#${Math.max(0, ...used) + 1}`;
    C.anchors.set(C.frame, [...pts, { id, x: px, y: py }]);
    C.selPoint = id;
  } else {
    C.anchors.set(C.frame, [...pts.filter((p) => p.id !== C.selected), { id: C.selected, x: px, y: py }]);
    C.selPoint = C.selected; C.selected = null;
  }
  C.dirty = true;
  render();
});
overlay.addEventListener("pointermove", (e) => {
  if (!C.drag) return;
  const [x, y] = imgCoords(e);
  C.drag.x = Math.round(x * 10) / 10; C.drag.y = Math.round(y * 10) / 10; C.dirty = true;
  drawOverlay();
});
overlay.addEventListener("pointerup", () => { if (C.drag) { C.drag = null; render(); } });

plan.addEventListener("click", (e) => {
  const r = plan.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
  let best = null, bd = 14;
  for (const h of planHits) { const d = Math.hypot(h.x - x, h.y - y); if (d < bd) { bd = d; best = h.id; } }
  if (!best) {   // si no hay un punto cerca, ¿hay una línea?
    let ld = 8;
    for (const l of lineHits) { const d = segDist([x, y], l.a, l.b); if (d < ld) { ld = d; best = l.id; } }
  }
  if (best) { C.selected = C.selected === best ? null : best; C.selPoint = null; render(); }
});
plan.addEventListener("mousemove", (e) => {
  const r = plan.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
  const h = planHits.find((p) => Math.hypot(p.x - x, p.y - y) < 12) || lineHits.find((l) => segDist([x, y], l.a, l.b) < 8);
  plan.title = h ? C.byId[h.id].name : "";
});

$("pts").addEventListener("click", (e) => {
  const del = e.target.closest("[data-del]");
  if (del) { C.anchors.set(C.frame, ptsOf(C.frame).filter((p) => p.id !== del.dataset.del)); C.dirty = true; C.selPoint = null; render(); return; }
  const row = e.target.closest("[data-id]"); if (row) { C.selPoint = row.dataset.id; render(); }
});
$("anchors").addEventListener("click", (e) => { const b = e.target.closest("[data-frame]"); if (b) goto(+b.dataset.frame); });
$("anchorStrip").addEventListener("click", (e) => { const b = e.target.closest("[data-frame]"); if (b) goto(+b.dataset.frame); });
document.querySelectorAll("[data-step]").forEach((b) => (b.onclick = () => goto(C.frame + (+b.dataset.step) * (C.fps / 30))));
$("slider").addEventListener("input", (e) => goto(+e.target.value));
$("showCurrent").addEventListener("change", drawOverlay);
window.addEventListener("keydown", (e) => {
  if (e.target.matches("input, textarea, select")) return;
  if (e.key === "ArrowRight") { e.preventDefault(); goto(C.frame + (e.shiftKey ? C.fps : 1)); }
  else if (e.key === "ArrowLeft") { e.preventDefault(); goto(C.frame - (e.shiftKey ? C.fps : 1)); }
  else if (e.key === "Escape") { C.selected = null; C.selPoint = null; render(); }
  else if ((e.key === "Delete" || e.key === "Backspace") && C.selPoint) {
    C.anchors.set(C.frame, ptsOf(C.frame).filter((p) => p.id !== C.selPoint)); C.selPoint = null; C.dirty = true; render();
  }
});
window.addEventListener("beforeunload", (e) => { if (C.dirty) { e.preventDefault(); e.returnValue = ""; } });
new ResizeObserver(render).observe(document.body);

// ---------- guardar y aplicar ----------
function camMode() { return document.querySelector('input[name="camMode"]:checked')?.value || "fixed"; }
function serialize() {
  return { camera: camMode(), anchors: [...C.anchors.entries()].filter(([, p]) => p.length).sort((a, b) => a[0] - b[0]).map(([frame, points]) => ({ frame, points })) };
}
async function save() {
  C.match = await api(`/api/matches/${encodeURIComponent(C.id)}`, {
    method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ calibration: serialize() }),
  });
  C.dirty = false;
}
$("saveBtn").onclick = async () => { try { await save(); toast("Puntos guardados"); } catch (e) { toast(`No se pudo guardar: ${e.message}`); } };
$("applyBtn").onclick = async () => {
  const total = [...C.anchors.values()].reduce((s, p) => s + p.length, 0);
  if (total < 4) { toast("Hacen falta al menos 4 puntos en total"); return; }
  try {
    await save();
    await api(`/api/matches/${encodeURIComponent(C.id)}/recalibrate`, { method: "POST" });
    $("applyBtn").disabled = true;
    poll();
  } catch (e) { toast(e.message); }
};
async function poll() {
  const m = await api(`/api/matches/${encodeURIComponent(C.id)}`);
  if (m.status === "processing") {
    const stage = m.stage === "recompute" ? "Recalculando métricas" : (camMode() === "fixed" ? "Calibrando la cámara fija con las líneas del campo" : "Siguiendo el movimiento de la cámara");
    $("status").innerHTML = `${stage}… ${fmt(100 * (m.progress || 0))} %<div class="bar"><i style="width:${100 * (m.progress || 0)}%"></i></div>`;
    setTimeout(poll, 2000);
    return;
  }
  $("applyBtn").disabled = false;
  if (m.calib_error) { $("status").innerHTML = `<span style="color:var(--danger)">${esc(m.calib_error)}</span>`; return; }
  C.data = await api(`data/${encodeURIComponent(C.id)}.json?t=${Date.now()}`);
  const cal = C.data.calibration || {};
  $("status").innerHTML = cal.method === "fixed"
    ? `Cámara fija calibrada: las líneas del modelo explican el ${fmt(100 * (cal.explained ?? 0))} % de las líneas blancas detectadas (${cal.clicks} clics + ${cal.line_points} puntos de línea). <a href="partido.html?id=${encodeURIComponent(C.id)}">Abrir análisis</a>`
    : `Calibración aplicada: ${fmt(100 * (cal.coverage ?? 0))} % del vídeo calibrado. Revisa otros fotogramas: la línea discontinua muestra el resultado. <a href="partido.html?id=${encodeURIComponent(C.id)}">Abrir análisis</a>`;
  render();
}

(async function init() {
  if (!C.id) { location.href = "index.html"; return; }
  C.match = await api(`/api/matches/${encodeURIComponent(C.id)}`);
  const A = teamInfo(C.match, "A"), B = teamInfo(C.match, "B");
  renderTopbar("match", [{ text: "Partidos", href: "index.html" }, { text: `${A.name} – ${B.name}`, href: `partido.html?id=${encodeURIComponent(C.id)}` }, { text: "Calibrar campo" }]);
  $("navExtra").innerHTML = `<a href="partido.html?id=${encodeURIComponent(C.id)}">Análisis</a><a class="active" href="calibrar.html?id=${encodeURIComponent(C.id)}">Calibrar</a><a href="informe.html?id=${encodeURIComponent(C.id)}">Informe</a>`;
  C.data = await api(`data/${encodeURIComponent(C.id)}.json`);
  const lm = C.data.meta.landmarks || await api("assets/landmarks.json");   // puntos con las medidas de este campo
  C.landmarks = lm.points;
  C.lines = (lm.lines || []).map((l) => ({ ...l, line: true, x: l.axis === "x" ? l.value : NaN, y: l.axis === "y" ? l.value : NaN }));
  C.byId = Object.fromEntries([...lm.points, ...C.lines].map((p) => [p.id, p]));
  C.fps = C.data.meta.fps; C.n = C.data.meta.frames; C.w = C.data.meta.width; C.h = C.data.meta.height;
  setPitchProfile(C.data.meta.profile);
  $("slider").max = C.n - 1;
  for (const a of C.match.calibration?.anchors || []) C.anchors.set(a.frame, a.points.filter((p) => lmOf(p.id)));
  const mode = C.match.calibration?.camera || ((C.match.calibration?.anchors || []).length > 1 ? "moving" : "fixed");
  for (const r of document.querySelectorAll('input[name="camMode"]')) {
    r.checked = r.value === mode;
    r.addEventListener("change", () => { C.dirty = true; });
  }
  video.src = `data/${encodeURIComponent(C.id)}.mp4`;
  await new Promise((res) => video.addEventListener("loadeddata", res, { once: true }));
  // calibración guiada: si el control de calidad marcó fotogramas malos, se proponen para marcar puntos
  const todo = (new URLSearchParams(location.search).get("frames") || "").split(",").map(Number).filter((f) => f >= 0 && f < C.n);
  if (todo.length) {
    $("todoFrames").hidden = false;
    const draw = () => ($("todoList").innerHTML = todo.map((f) => `<button data-frame="${f}" class="${f === C.frame ? "cur" : ""}">${mmss(f / C.fps)}<em>${ptsOf(f).length >= 4 ? "✓ hecho" : `${ptsOf(f).length} pts`}</em></button>`).join(""));
    $("todoList").addEventListener("click", (e) => { const b = e.target.closest("[data-frame]"); if (b) { goto(+b.dataset.frame); draw(); } });
    C.onRender = draw; draw();
  }
  const first = todo[0] ?? [...C.anchors.keys()].sort((a, b) => a - b)[0];
  goto(first ?? 0);
  if (C.match.status === "processing" && ["calibrate", "recompute"].includes(C.match.stage)) { $("applyBtn").disabled = true; poll(); }
})();
