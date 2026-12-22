"use strict";
/* Calibración manual del campo: el usuario marca puntos conocidos en algunos fotogramas.
   El servidor propaga esa calibración a todo el vídeo con el movimiento de la cámara. */

const C = {
  id: qs("id"), match: null, data: null, fps: 25, n: 0, w: 1920, h: 1080,
  frame: 0, anchors: new Map(),   // frame -> [{id, x, y}]
  landmarks: [], lines: [], byId: {}, selected: null, selPoint: null, drag: null, dirty: false,
  guia: null, mask: null, maskKey: null, best: [],   // calibración guiada: cámara fija, capa de líneas, mejores fotogramas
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

// Metros que se pueden pedir en cada punto: en la banda lejana de una cámara baja un solo píxel son 0,7 m, así que un clic
// perfecto puede quedar a más de un metro. Se admite lo que ocupan ahí 8 px de un vídeo de 1920 (mínimo 1 m, máximo 8).
function tolerancias(f, H) {
  const d = 8 * C.w / 1920;
  return ptsOf(f).map((p) => {
    const a = homApply(H, p.x, p.y), lm = lmOf(p.id);
    const m = [[d, 0], [0, d], [0, -d]].map(([x, y]) => {
      const b = homApply(H, p.x + x, p.y + y);
      return a && b ? Math.hypot(Number.isNaN(lm.x) ? 0 : b[0] - a[0], Number.isNaN(lm.y) ? 0 : b[1] - a[1]) : 0;
    });
    return Math.min(8, Math.max(1, ...m.filter(Number.isFinite)));
  });
}
// Si los puntos de este fotograma son los que ya se aplicaron, se juzgan con el resultado (todo el vídeo y la lente);
// si se acaban de tocar, con lo que sale de esta imagen sola.
const firma = (f) => ptsOf(f).map((p) => `${p.id}:${Math.round(p.x)},${Math.round(p.y)}`).sort().join("|");
const recuerdaAplicados = () => { C.aplicados = new Map([...C.anchors.keys()].map((f) => [f, firma(f)])); };
const aplicadaH = (f) => (C.data?.calibration?.method === "marcas" && ptsOf(f).length && C.aplicados?.get(f) === firma(f) && currentHFromData(f)) || null;
const juicioH = (f) => aplicadaH(f) || frameH(f);

// Error de cada punto con la calibración hecha SIN él (validación cruzada): con lo justo, el ajuste siempre
// encaja; si al quitar un punto los demás no lo predicen, la calibración no está comprobada.
// ¿Los puntos del campo marcados están casi en una línea? Entonces la homografía no queda fijada en la otra dirección
// aunque el error salga bajo. Ancho de la nube en metros en su dirección más estrecha (componentes principales).
function anchoNube(f) {
  const q = ptsOf(f).map((p) => lmOf(p.id)).filter((lm) => !lm.line && Number.isFinite(lm.x) && Number.isFinite(lm.y));
  if (q.length < 3) return null;
  const mx = q.reduce((s, p) => s + p.x, 0) / q.length, my = q.reduce((s, p) => s + p.y, 0) / q.length;
  let sxx = 0, syy = 0, sxy = 0;
  for (const p of q) { sxx += (p.x - mx) ** 2; syy += (p.y - my) ** 2; sxy += (p.x - mx) * (p.y - my); }
  sxx /= q.length; syy /= q.length; sxy /= q.length;
  const tr = sxx + syy, det = sxx * syy - sxy * sxy;
  const lmin = Math.max(0, tr / 2 - Math.sqrt(Math.max(0, tr * tr / 4 - det)));
  return 2 * Math.sqrt(lmin);                               // ± 1 desviación típica en la dirección estrecha
}

function looErrors(f) {
  const pts = ptsOf(f);
  return pts.map((p, i) => {
    const rest = pts.filter((_, j) => j !== i);
    const H = homSolve(rest.map((q) => [[q.x, q.y], [lmOf(q.id).x, lmOf(q.id).y]]));
    if (!H) return null;
    const q = homApply(H, p.x, p.y), lm = lmOf(p.id);
    if (!q) return null;
    return Math.hypot(Number.isNaN(lm.x) ? 0 : q[0] - lm.x, Number.isNaN(lm.y) ? 0 : q[1] - lm.y);
  });
}

// ---------- dibujo ----------
let mira = null;                                          // dónde está la mira del teclado, en píxeles del vídeo
function drawOverlay() {
  const { ctx, w } = fitCanvas(overlay);
  ctx.clearRect(0, 0, overlay.width, overlay.height);
  const s = w / C.w;
  const H = juicioH(C.frame);
  if (H) {
    const Hpi = homInv(H);
    if (Hpi) drawPitchOnImage(ctx, Hpi, s, { color: "rgba(159,232,112,.95)", width: 2, imgW: C.w, imgH: C.h });
  } else if ($("showCurrent").checked) {
    const Hc = currentHFromData(C.frame);
    const Hpi = Hc && homInv(Hc);
    if (Hpi) drawPitchOnImage(ctx, Hpi, s, { color: "rgba(255,255,255,.55)", width: 1.5, dash: [6, 5], imgW: C.w, imgH: C.h });
  }
  const Hj = juicioH(C.frame), errs = Hj ? errors(C.frame, Hj) : [], tol = Hj ? tolerancias(C.frame, Hj) : [];
  ptsOf(C.frame).forEach((p, i) => {
    const x = p.x * s, y = p.y * s, sel = C.selPoint === p.id;
    ctx.beginPath(); ctx.arc(x, y, sel ? 9 : 7, 0, Math.PI * 2);
    ctx.fillStyle = errs[i] > tol[i] ? "#f87171" : "#9fe870"; ctx.fill();
    ctx.lineWidth = 2; ctx.strokeStyle = "#0b0f0d"; ctx.stroke();
    if (sel) { ctx.beginPath(); ctx.arc(x, y, 14, 0, Math.PI * 2); ctx.strokeStyle = "#fff"; ctx.stroke(); }
    ctx.font = "600 12px -apple-system, sans-serif"; ctx.fillStyle = "#fff"; ctx.textAlign = "left"; ctx.textBaseline = "middle";
    ctx.strokeStyle = "rgba(0,0,0,.7)"; ctx.lineWidth = 3;
    ctx.strokeText(shortName(p.id), x + 12, y); ctx.fillText(shortName(p.id), x + 12, y);
  });
  if (mira && C.selected && document.activeElement === overlay) {   // mira del teclado
    const x = mira[0] * s, y = mira[1] * s;
    for (const [c, g] of [["#0b0f0d", 4], ["#ffdc45", 2]]) { ctx.strokeStyle = c; ctx.lineWidth = g; ctx.beginPath(); ctx.moveTo(x - 16, y); ctx.lineTo(x - 4, y); ctx.moveTo(x + 4, y); ctx.lineTo(x + 16, y); ctx.moveTo(x, y - 16); ctx.lineTo(x, y - 4); ctx.moveTo(x, y + 4); ctx.lineTo(x, y + 16); ctx.stroke(); }
  }
  $("hintPill").textContent = C.selected ? `Haz clic en la imagen: ${C.byId[C.selected].name}${C.byId[C.selected].line ? " (en cualquier sitio de la línea)" : ""}` : ptsOf(C.frame).length ? "Arrastra un punto para ajustarlo" : "Elige un punto o una línea en el plano →";
}

function shortName(id) {
  const n = (window.t || String)(labelOf(id));           // traducir antes de recortar: un texto cortado ya no se reconoce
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
  const pts = ptsOf(C.frame), H = juicioH(C.frame), errs = H ? errors(C.frame, H) : [], tol = H ? tolerancias(C.frame, H) : [];
  $("frameInfo").textContent = `· ${mmss(C.frame / C.fps)} (frame ${C.frame})`;
  $("pts").innerHTML = pts.length ? pts.map((p, i) => `<div class="pt ${C.selPoint === p.id ? "sel" : ""}" data-id="${p.id}" tabindex="0" data-pulsa>
      <span>${esc(labelOf(p.id))}</span>
      <span class="err ${errs[i] > tol[i] ? "bad" : ""}">${H ? `${fmt(errs[i], 1)} m` : ""}</span>
      <button data-del="${p.id}" title="Quitar" aria-label="Quitar punto"><svg class="icon" viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M5 5l10 10M15 5L5 15"/></svg></button></div>`).join("")
    : `<div class="empty">Ninguno todavía.</div>`;
  const q = $("quality");
  // cada punto aporta 2 ecuaciones y cada clic sobre una línea, 1; la homografía necesita 8
  const neq = pts.reduce((s, p) => s + (lmOf(p.id).line ? 1 : 2), 0);
  if (!H) { q.className = "quality"; q.textContent = pts.length ? "Aún no hay bastantes puntos para la vista previa de este fotograma (4 puntos, o menos si añades clics sobre líneas). Aun así, ya cuentan en el ajuste conjunto." : "Marca puntos o líneas que se vean en este fotograma."; }
  else {
    const fuera = errs.filter((e, i) => e > tol[i]), maxe = Math.max(0, ...fuera);
    const loo = looErrors(C.frame), unk = loo.filter((e) => e == null).length, maxl = Math.max(0, ...loo.filter((e) => e != null)), firme = loo.every((e, i) => e == null || e <= 2 * tol[i]);
    if (aplicadaH(C.frame)) {
      q.className = `quality ${fuera.length ? "warn" : "ok"}`;
      q.textContent = fuera.length ? `Hay un punto que no encaja (${fmt(maxe, 1)} m): revisa el marcado en rojo.` : "Aplicado: estos puntos cuadran con el campo calculado para todo el vídeo.";
    } else if (neq <= 8) { q.className = "quality warn"; q.textContent = "Con lo justo para calibrar, siempre encaja: añade 1–2 puntos más para comprobar que es correcto."; }
    else if ((anchoNube(C.frame) ?? 99) < 4) { q.className = "quality warn"; q.textContent = "Los puntos están casi en una misma línea del campo: así la calibración no queda fijada aunque encaje. Añade un punto lejos de esa línea (otra área, el círculo o una esquina)."; }
    else if (fuera.length) { q.className = "quality warn"; q.textContent = `Hay un punto que no encaja (${fmt(maxe, 1)} m): revisa el marcado en rojo.`; }
    else if (unk) { q.className = "quality warn"; q.textContent = `Encaja, pero aún no se puede comprobar: sin ${unk === 1 ? "uno de los puntos" : `${unk} de los puntos`} no queda bastante para calibrar. Añade puntos en otra zona del campo (no todos en la misma línea).`; }
    else if (firme) { q.className = "quality ok"; q.textContent = `Calibración comprobada: quitando cada punto, los demás lo predicen con ${fmt(maxl, 1)} m de error como mucho.`; }
    else { q.className = "quality warn"; q.textContent = `Encaja con los puntos marcados, pero no se sostiene: quitando un punto, los demás lo sitúan a ${fmt(maxl, 1)} m. Revisa qué es cada línea o añade puntos en otra zona.`; }
  }
  const frames = [...C.anchors.keys()].filter((f) => ptsOf(f).length).sort((a, b) => a - b);
  const res = C.data?.calibration?.residual_m || {};
  $("anchors").innerHTML = frames.length ? frames.map((f) => {
    const r = res[String(f)];
    const tag = r == null ? "" : ` · <span style="color:${r > 1.5 ? "var(--warn)" : "var(--accent)"}">${fmt(r, 1)} m</span>`;
    // puntos que el cálculo apartó por no cuadrar con los demás (se avisa mientras sigan donde estaban)
    const mal = (C.data?.calibration?.bad_marks || []).filter((b) => Math.abs(b.frame - f) <= C.fps && ptsOf(f).some((p) => Math.abs(p.x - b.x) < 2 && Math.abs(p.y - b.y) < 2)).length;
    const aviso = mal ? ` · <span style="color:var(--warn)">${mal === 1 ? "1 punto no cuadra" : `${mal} puntos no cuadran`}</span>` : "";
    return `<button data-frame="${f}" class="${f === C.frame ? "cur" : ""}" title="${mal ? "Hay puntos que no cuadran con los demás y no se han usado: revísalos" : r == null ? "Aún no aplicado" : "Error medio de sus puntos tras aplicar"}">${mmss(f / C.fps)}<em>${ptsOf(f).length} pts${tag}${aviso}</em></button>`;
  }).join("") : `<div class="empty">Ninguno. Hacen falta al menos 4 puntos en total, que no estén todos en la misma línea.</div>`;
  $("anchorStrip").innerHTML = frames.map((f) => `<i data-teclado="lista de fotogramas" class="${ptsOf(f).length < 4 ? "partial" : ""}" style="left:${(100 * f) / Math.max(1, C.n - 1)}%" data-frame="${f}" title="${mmss(f / C.fps)}"></i>`).join("");
  $("timeLabel").textContent = mmss(C.frame / C.fps);
  $("slider").value = C.frame;
}

function render() { drawOverlay(); drawPlan(); drawSide(); drawBest(); C.onRender?.(); }

// ---------- calibración guiada: líneas detectadas e imán ----------
const lineLayer = $("lineLayer"), bgLayer = $("bgLayer");
let linesTimer = null;
function layerKey() { return $("showBg").checked && C.guia?.fija ? "fondo" : String(C.frame); }
function loadLines() {
  bgLayer.hidden = !($("showBg").checked && C.guia?.fija);
  if (!$("showLines").checked) { lineLayer.hidden = true; C.mask = null; C.maskKey = null; return; }
  const key = layerKey();
  if (key === C.maskKey) { lineLayer.hidden = false; return; }
  lineLayer.hidden = true; C.mask = null;
  clearTimeout(linesTimer);
  linesTimer = setTimeout(async () => {
    try {
      const r = await api(`/api/matches/${encodeURIComponent(C.id)}/guia?lineas=${key}`);
      if (key !== layerKey()) return;                     // el usuario ya se ha movido a otro fotograma
      const img = new Image();
      img.onload = () => {
        if (key !== layerKey()) return;
        const cv = document.createElement("canvas"); cv.width = img.naturalWidth; cv.height = img.naturalHeight;
        const cx = cv.getContext("2d"); cx.drawImage(img, 0, 0);
        const a = cx.getImageData(0, 0, cv.width, cv.height).data;
        const m = new Uint8Array(cv.width * cv.height);
        for (let i = 0; i < m.length; i++) m[i] = a[4 * i + 3] > 0 ? 1 : 0;
        C.mask = { w: cv.width, h: cv.height, data: m }; C.maskKey = key;
        lineLayer.src = img.src; lineLayer.hidden = false;
      };
      img.src = `${r.lineas}?t=${Date.now()}`;
    } catch (e) { /* sin capa: se sigue marcando a mano */ }
  }, 200);
}
// el clic se pega al píxel de línea detectada más cercano (radio ~14 px de pantalla), salvo con Alt
function snap(x, y, e) {
  if (!C.mask || e.altKey) return [x, y];
  const { w, h, data } = C.mask, sx = w / C.w, sy = h / C.h;
  const R = Math.round(14 * C.w / overlay.getBoundingClientRect().width * sx);
  const cx = Math.round(x * sx), cy = Math.round(y * sy);
  let best = null, bd = R * R + 1;
  for (let dy = -R; dy <= R; dy++) {
    const yy = cy + dy; if (yy < 0 || yy >= h) continue;
    for (let dx = -R; dx <= R; dx++) {
      const xx = cx + dx; if (xx < 0 || xx >= w) continue;
      const d = dx * dx + dy * dy;
      if (d < bd && data[yy * w + xx]) { bd = d; best = [xx / sx, yy / sy]; }
    }
  }
  return best || [x, y];
}
function drawBest() {
  if (!C.best.length) return;
  $("bestFrames").hidden = false;
  $("bestList").innerHTML = C.best.map((f) => `<button data-frame="${f}" class="${f === C.frame ? "cur" : ""}">${mmss(f / C.fps)}<em>${ptsOf(f).length >= 4 ? "✓ hecho" : `${ptsOf(f).length} pts`}</em></button>`).join("");
}
$("bestList").addEventListener("click", (e) => { const b = e.target.closest("[data-frame]"); if (b) goto(+b.dataset.frame); });
$("showLines").addEventListener("change", loadLines);
$("showBg").addEventListener("change", loadLines);

// ---------- navegación ----------
function goto(f) {
  C.frame = Math.max(0, Math.min(C.n - 1, Math.round(f)));
  C.selPoint = null;
  video.currentTime = (C.frame + 0.5) / C.fps;
}
video.addEventListener("seeked", () => { render(); loadLines(); });

// ---------- interacción ----------
function imgCoords(e) {
  const r = overlay.getBoundingClientRect();
  return [(e.clientX - r.left) * C.w / r.width, (e.clientY - r.top) * C.h / r.height];
}
// con el teclado: en el plano las flechas eligen el punto; en el vídeo mueven la mira (o el punto ya elegido) e Intro marca
plan.addEventListener("keydown", (e) => {
  const paso = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[e.key];
  if (e.key === "Enter" && C.selected) { e.preventDefault(); mira ??= [C.w / 2, C.h / 2]; overlay.focus(); return; }
  if (!paso) return;
  e.preventDefault(); e.stopPropagation();
  const ids = [...planHits, ...lineHits].map((h) => h.id).filter((x, i, a) => a.indexOf(x) === i), i = ids.indexOf(C.selected);
  C.selected = ids[(i < 0 ? (paso > 0 ? 0 : ids.length - 1) : i + paso + ids.length) % ids.length]; C.selPoint = null; render();
  plan.setAttribute("aria-label", C.byId[C.selected].name);
});
overlay.addEventListener("keydown", (e) => {
  const d = { ArrowRight: [1, 0], ArrowLeft: [-1, 0], ArrowDown: [0, 1], ArrowUp: [0, -1] }[e.key], k = e.shiftKey ? 20 : 2;
  const p = !C.selected && C.selPoint && ptsOf(C.frame).find((q) => q.id === C.selPoint);
  if (d && p) { p.x = Math.round((p.x + d[0] * k / 2) * 10) / 10; p.y = Math.round((p.y + d[1] * k / 2) * 10) / 10; C.dirty = true; }
  else if (d && C.selected) { mira ??= [C.w / 2, C.h / 2]; mira = [Math.max(0, Math.min(C.w, mira[0] + d[0] * k)), Math.max(0, Math.min(C.h, mira[1] + d[1] * k))]; }
  else if (e.key === "Enter" && C.selected) { mira ??= [C.w / 2, C.h / 2]; marcar(...mira); e.preventDefault(); return; }
  else return;
  e.preventDefault(); e.stopPropagation(); render();
});
overlay.addEventListener("focus", () => render()); overlay.addEventListener("blur", () => render());
overlay.addEventListener("pointerdown", (e) => {
  const [x, y] = imgCoords(e);
  const pts = ptsOf(C.frame);
  const near = pts.find((p) => Math.hypot(p.x - x, p.y - y) < 18 * C.w / overlay.getBoundingClientRect().width);
  if (near && !C.selected) { C.selPoint = near.id; C.drag = near; overlay.setPointerCapture(e.pointerId); render(); return; }
  if (!C.selected) { toast("Primero elige en el plano qué punto o línea vas a marcar"); return; }
  marcar(...snap(x, y, e));
});
function marcar(sxp, syp) {
  const pts = ptsOf(C.frame), px = Math.round(sxp * 10) / 10, py = Math.round(syp * 10) / 10;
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
}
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
  let m;
  try { m = await api(`/api/matches/${encodeURIComponent(C.id)}`); }
  catch (e) {                                              // sigue preguntando: la calibración puede haber acabado cuando vuelva
    $("status").textContent = e.caida ? "Pizarra no responde. Se vuelve a intentar solo." : e.message;
    if (e.caida) setTimeout(poll, 3000); else $("applyBtn").disabled = false;
    return;
  }
  if (m.status === "processing") {
    const stage = m.stage === "recompute" ? "Recalculando métricas" : (camMode() === "fixed" ? "Calibrando la cámara fija con las líneas del campo" : "Siguiendo el movimiento de la cámara");
    $("status").innerHTML = `${stage}… ${fmt(100 * (m.progress || 0))} %<div class="bar"><i style="width:${100 * (m.progress || 0)}%"></i></div>`;
    setTimeout(poll, 2000);
    return;
  }
  $("applyBtn").disabled = false;
  if (m.calib_error || m.status === "error") { $("status").innerHTML = `<span style="color:var(--danger)">${esc(m.calib_error || m.error)}</span>`; return; }
  C.data = await api(`data/${encodeURIComponent(C.id)}.json?t=${Date.now()}`);
  await ponCampo();
  const cal = C.data.calibration || {};
  $("status").innerHTML = cal.method === "fixed"
    ? `Cámara fija calibrada: las líneas del modelo explican el ${fmt(100 * (cal.explained ?? 0))} % de las líneas blancas detectadas (${cal.clicks} clics + ${cal.line_points} puntos de línea). <a href="partido.html?id=${encodeURIComponent(C.id)}">Abrir análisis</a>`
    : `Calibración aplicada: ${fmt(100 * (cal.coverage ?? 0))} % del vídeo calibrado. Revisa otros fotogramas: la línea discontinua muestra el resultado. <a href="partido.html?id=${encodeURIComponent(C.id)}">Abrir análisis</a>`;
  recuerdaAplicados();
  drawPlano();
  render();
  drawPreview().catch(() => {});
}


// ---------- el campo visto desde arriba, reconstruido con las líneas de todo el vídeo ----------
function drawPlano() {
  const cal = C.data?.calibration || {}, el = $("plano");
  el.hidden = cal.track !== "panorama";
  if (el.hidden) return;
  $("planoImg").src = `data/${encodeURIComponent(C.id)}_plano.jpg?t=${Date.now()}`;
  $("planoImg").onerror = () => { el.hidden = true; };
  $("planoMedidas").textContent = cal.pitch ? `Pizarra calcula que el campo mide ${fmt(cal.pitch.length, 1)} × ${fmt(cal.pitch.width, 1)} m. Si sabes las medidas exactas, ponlas en la ficha del partido y vuelve a calibrar.` : "";
}

// ---------- vista previa en 3 fotogramas: la calibración del servidor sobre momentos sin puntos marcados ----------
async function drawPreview() {
  const hs = C.data?.homs; if (!hs?.H) return;
  const marked = [...C.anchors.keys()];
  const ok = (f) => currentHFromData(f) && !marked.some((m) => Math.abs(m - f) < 5 * C.fps);
  const frames = [0.2, 0.5, 0.8].map((q) => {
    for (let d = 0; d < C.n * 0.15; d += C.fps) for (const f of [q * C.n + d, q * C.n - d]) if (f >= 0 && f < C.n && ok(f)) return Math.round(f);
    return null;
  }).filter((f) => f != null);
  if (!frames.length) return;
  $("preview").hidden = false;
  const v = document.createElement("video"); v.muted = true; v.src = video.currentSrc || video.src;
  await new Promise((res) => v.addEventListener("loadeddata", res, { once: true }));
  const list = $("previewList"); list.innerHTML = "";
  for (const f of frames) {
    await new Promise((res) => { v.addEventListener("seeked", res, { once: true }); v.currentTime = (f + 0.5) / C.fps; });
    const cv = document.createElement("canvas"); cv.width = 320; cv.height = Math.round(320 * C.h / C.w);
    cv.style.cssText = "width:100%;border-radius:6px;display:block"; cv.setAttribute("aria-hidden", "true");
    const bt = document.createElement("button"); bt.type = "button"; bt.title = mmss(f / C.fps); bt.setAttribute("aria-label", mmss(f / C.fps));
    bt.style.cssText = "background:none;border:0;padding:0;cursor:pointer;display:block;width:100%;border-radius:6px"; bt.className = "con-foco"; bt.appendChild(cv);
    const ctx = cv.getContext("2d"); ctx.drawImage(v, 0, 0, cv.width, cv.height);
    const Hpi = homInv(currentHFromData(f));
    if (Hpi) drawPitchOnImage(ctx, Hpi, cv.width / C.w, { color: "rgba(159,232,112,.95)", width: 1.5, imgW: C.w, imgH: C.h });
    bt.onclick = () => goto(f);
    list.appendChild(bt);
  }
}

// puntos y dibujo con las medidas de este campo; se repite al aplicar, porque la calibración puede haberlas calculado
async function ponCampo() {
  const lm = C.data.meta.landmarks || await api("assets/landmarks.json");   // puntos con las medidas de este campo
  C.landmarks = lm.points;
  C.lines = (lm.lines || []).map((l) => ({ ...l, line: true, x: l.axis === "x" ? l.value : NaN, y: l.axis === "y" ? l.value : NaN }));
  C.byId = Object.fromEntries([...lm.points, ...C.lines].map((p) => [p.id, p]));
  C.fps = C.data.meta.fps; C.n = C.data.meta.frames; C.w = C.data.meta.width; C.h = C.data.meta.height;
  setPitchProfile(C.data.meta.profile);
}

(async function init() {
  if (!C.id) { location.href = "index.html"; return; }
  C.match = await api(`/api/matches/${encodeURIComponent(C.id)}`);
  const A = teamInfo(C.match, "A"), B = teamInfo(C.match, "B");
  renderTopbar("match", [{ text: "Partidos", href: "index.html" }, { text: `${A.name} – ${B.name}`, href: `partido.html?id=${encodeURIComponent(C.id)}` }, { text: "Calibrar campo" }]);
  matchNav(C.id, "calibrar");
  // si el campo no se reconoció nunca, el partido aún no tiene datos: basta con el vídeo y sus medidas
  C.data = C.match.status === "error" || C.match.needs_calibration
    ? await api(`/api/matches/${encodeURIComponent(C.id)}/medidas`) : await api(`data/${encodeURIComponent(C.id)}.json`);
  await ponCampo();
  $("slider").max = C.n - 1;
  for (const a of C.match.calibration?.anchors || []) C.anchors.set(a.frame, a.points.filter((p) => lmOf(p.id)));
  const eligeModo = (mode) => { for (const r of document.querySelectorAll('input[name="camMode"]')) r.checked = r.value === mode; };
  for (const r of document.querySelectorAll('input[name="camMode"]')) r.addEventListener("change", () => { C.dirty = true; C.modoElegido = true; });
  const guardado = C.match.calibration?.camera;
  eligeModo(guardado || ((C.match.calibration?.anchors || []).length > 1 ? "moving" : "fixed"));
  // Mirar el vídeo entero para saber si la cámara está fija puede tardar: la página no espera, se completa cuando llega
  if (C.match.status !== "processing") recuerdaAplicados();
  api(`/api/matches/${encodeURIComponent(C.id)}/guia`).then((guia) => {
    C.guia = guia;
    if (guia.fija) { $("bgWrap").hidden = false; bgLayer.src = guia.fondo; }
    // sin calibración guardada, el modo sale de mirar el vídeo: si la mediana sale borrosa, la cámara se mueve
    if (!guardado && !C.modoElegido) eligeModo(guia.fija ? "fixed" : "moving");
    render();
  }).catch(() => {});
  video.src = `data/${encodeURIComponent(C.id)}.mp4`;
  await new Promise((res) => video.addEventListener("loadeddata", res, { once: true }));
  // calibración guiada: si el control de calidad marcó fotogramas malos, se proponen para marcar puntos
  const todo = (new URLSearchParams(location.search).get("frames") || "").split(",").filter((t) => t.trim() !== "").map(Number).filter((f) => f >= 0 && f < C.n);
  if (todo.length) {
    $("todoFrames").hidden = false;
    const draw = () => ($("todoList").innerHTML = todo.map((f) => `<button data-frame="${f}" class="${f === C.frame ? "cur" : ""}">${mmss(f / C.fps)}<em>${ptsOf(f).length >= 4 ? "✓ hecho" : `${ptsOf(f).length} pts`}</em></button>`).join(""));
    $("todoList").addEventListener("click", (e) => { const b = e.target.closest("[data-frame]"); if (b) { goto(+b.dataset.frame); draw(); } });
    C.onRender = draw; draw();
  }
  const first = todo[0] ?? [...C.anchors.keys()].sort((a, b) => a - b)[0];
  goto(first ?? 0);
  api(`/api/matches/${encodeURIComponent(C.id)}/guia?mejores=1`).then((g) => {
    C.best = g.mejores || [];
    if (first == null && !C.frame && !C.anchors.size && C.best.length) goto(C.best[0]);     // si ya se ha movido, no se le mueve
    else render();
  }).catch(() => {});
  drawPlano();
  drawPreview().catch(() => {});
  if (C.match.status === "processing" && ["calibrate", "recompute"].includes(C.match.stage)) { $("applyBtn").disabled = true; poll(); }
})().catch((e) => noAbre(e));                               // nunca una página a medias sin explicación
