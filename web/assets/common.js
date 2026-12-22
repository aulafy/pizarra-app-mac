"use strict";
/* Utilidades compartidas: formato, datos de partidos, dibujo del campo. */

// Geometría del campo del partido (fútbol 11 por defecto). setPitchProfile la cambia con el perfil del partido.
const PITCH = { L: 105, W: 68, pbW: 40.32, pbD: 16.5, gbW: 18.32, gbD: 5.5, R: 9.15, spot: 11 };
function setPitchProfile(p) {
  if (!p) return;
  const num = (v, d) => (Number.isFinite(+v) && +v > 0 ? +v : d);
  Object.assign(PITCH, {
    L: num(p.length, 105), W: num(p.width, 68), pbW: num(p.box_width, 40.32), pbD: num(p.box_depth, 16.5),
    gbW: +p.goal_area_width >= 0 ? +p.goal_area_width : 18.32, gbD: +p.goal_area_depth >= 0 ? +p.goal_area_depth : 5.5,
    R: num(p.centre_radius, 9.15), spot: num(p.penalty_spot, 11),
  });
}
const DEFAULT_COLORS = { A: "#3b82f6", B: "#ef4444" };
const REF_COLOR = "#eab308";
const _nf = {};
const fmt = (v, d = 0) => {
  if (v == null || Number.isNaN(v)) return "—";
  _nf[d] ??= new Intl.NumberFormat(LOCALE, { minimumFractionDigits: d, maximumFractionDigits: d });
  return _nf[d].format(v);
};
const mmss = (s) => `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
const $ = (id) => document.getElementById(id);
/** Reloj del partido (leído del marcador de la retransmisión) para un instante del vídeo; null si no hay marcador. */
function matchClock(meta, t) {
  const segs = meta?.scoreboard?.clock;
  if (!segs || !segs.length) {
    // sin marcador: reloj de los datos oficiales (la 1.ª parte empieza con el vídeo y la 2.ª en su saque de centro)
    const mc = meta?.match_clock;
    if (!mc) return null;
    return mc.ko2_s != null && t >= mc.ko2_s ? 2700 + (t - mc.ko2_s) : t + (mc.offset1_s || 0);
  }
  let best = null, bd = Infinity;
  for (const s of segs) {
    const d = t >= s.from_s - 30 && t <= s.to_s + 30 ? 0 : Math.min(Math.abs(t - s.from_s), Math.abs(t - s.to_s));
    if (d < bd) { bd = d; best = s; }
  }
  return t + best.offset;
}
/** Minuto del partido si se conoce (mm:ss del reloj del marcador); si no, el tiempo del vídeo. */
const clockOr = (meta, t) => { const c = matchClock(meta, t); return mmss(c == null ? t : c); };
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const qs = (k) => new URLSearchParams(location.search).get(k);

const LOCALE = window.PIZARRA_LANG === "en" ? "en-GB" : "es-ES";   // números y fechas según el idioma
function fmtDate(iso) {
  if (!iso) return "Sin fecha";
  const d = new Date(iso + (iso.length === 10 ? "T12:00:00" : ""));
  return d.toLocaleDateString(LOCALE, { weekday: "short", day: "numeric", month: "short", year: "numeric" });
}

/** Tracks en formato compacto (analytics/webdata.py): x, y y velocidad en enteros de 16 bits (base64); la distancia
 * acumulada (cd), la de alta intensidad (hi) y la velocidad media de 1 s (v1) se derivan aquí, igual que en Python. */
// Correcciones del entrenador en «Revisar equipos» (match.track_roles: etiqueta -> A | B | GK | REF | X)
function applyTrackRoles(data, match) {
  const R = match?.track_roles || {};
  for (const t of data.tracks || []) {
    const r = R[t.label]; if (!r) continue;
    if (r === "A" || r === "B") { t.team = r; if (t.role !== "player") t.role = "player"; }
    else if (r === "GK") t.role = "goalkeeper";
    else if (r === "REF") { t.role = "referee"; t.team = null; }
    else if (r === "X") { t.role = "other"; t.team = null; }
  }
  return data;
}

function expandTracks(data) {
  const fps = data.meta.fps, high = data.thresholds?.high_intensity_kmh ?? 19.8, w = Math.floor(fps);
  const dec = (s, scale) => {
    const bin = atob(s), n = bin.length >> 1, out = new Array(n);
    for (let i = 0; i < n; i++) {
      let q = bin.charCodeAt(2 * i) | (bin.charCodeAt(2 * i + 1) << 8);
      if (q & 0x8000) q -= 0x10000;
      out[i] = q === -32768 ? null : q / scale;
    }
    return out;
  };
  for (const t of data.tracks) {
    if (t.seg) {                                         // tramos con dato: solo donde se ve al jugador
      t.x = new Array(t.n).fill(null); t.y = new Array(t.n).fill(null); t.v = new Array(t.n).fill(null);
      for (const [k0, xq, yq, vq] of t.seg) {
        const xs = dec(xq, 100), ys = dec(yq, 100), vs = dec(vq, 10);
        for (let i = 0; i < xs.length; i++) { t.x[k0 + i] = xs[i]; t.y[k0 + i] = ys[i]; t.v[k0 + i] = vs[i]; }
      }
      delete t.seg; delete t.n;
    } else if (t.xq) {
      t.x = dec(t.xq, 100); t.y = dec(t.yq, 100); t.v = dec(t.vq, 10);
      delete t.xq; delete t.yq; delete t.vq;
    } else continue;
    const n = t.x.length, cd = new Array(n), hi = new Array(n), v1 = new Array(n).fill(null);
    let c = 0, h = 0;
    for (let k = 0; k < n; k++) {
      if (k && t.v[k] != null && t.x[k] != null && t.x[k - 1] != null) {
        const st = Math.hypot(t.x[k] - t.x[k - 1], t.y[k] - t.y[k - 1]);
        c += st; if (t.v[k] >= high) h += st;
      }
      cd[k] = c; hi[k] = h;
    }
    // media de 1 s centrada, solo con el segundo entero medido (como pandas rolling(fps, center, min_periods=fps))
    let sum = 0, cnt = 0;
    for (let k = 0; k < n; k++) {
      const add = t.v[k]; if (add != null) { sum += add; cnt++; }
      if (k >= w) { const rem = t.v[k - w]; if (rem != null) { sum -= rem; cnt--; } }
      const center = k - (w - 1) + Math.floor(w / 2);
      if (k >= w - 1 && cnt === w && center >= 0) v1[center] = sum / w;
    }
    t.cd = cd; t.hi = hi; t.v1 = v1;
  }
  return data;
}

// Filas que se abren al pulsarlas (data-pulsa): con el teclado, Intro o la barra hacen lo mismo que el clic
document.addEventListener("keydown", (e) => {
  const el = e.target;
  if ((e.key !== "Enter" && e.key !== " ") || !el.matches?.("[data-pulsa]")) return;
  e.preventDefault(); e.stopPropagation();
  const clave = ["i", "mid", "frame", "f", "sort", "id", "clip"].find((k) => el.dataset[k] != null), sel = clave && `[data-pulsa][data-${clave}="${CSS.escape(el.dataset[clave])}"]`;
  el.click();
  if (sel && !el.isConnected) document.querySelector(sel)?.focus({ preventScroll: true });   // la lista se ha vuelto a pintar
});

/** Copia un texto. En la ventana de la app el portapapeles moderno puede no estar permitido: queda el de siempre. */
async function copyText(txt) {
  try { await navigator.clipboard.writeText(txt); return true; } catch { /* sigue */ }
  const a = document.createElement("textarea"); a.value = txt; a.style.cssText = "position:fixed;opacity:0"; document.body.appendChild(a); a.select();
  let ok = false; try { ok = document.execCommand("copy"); } catch { /* sin permiso */ }
  a.remove(); return ok;
}

/** Segundos que faltan de un análisis, redondeados como los diría una persona. */
function etaText(s) {
  if (s == null || !Number.isFinite(s)) return "";
  if (s < 60) return "queda menos de 1 min";
  const m = s / 60;
  if (m < 10) return Math.round(m) === 1 ? "queda 1 min" : `quedan unos ${Math.round(m)} min`;
  const cinco = Math.round(m / 5) * 5, h = Math.floor(cinco / 60), resto = cinco % 60;
  if (cinco < 60) return `quedan unos ${cinco} min`;
  return resto ? `quedan unas ${h} h ${resto} min` : `quedan unas ${h} h`;
}

const MIN_PLAYER_SPEED_S = 60;                          // «por minuto» pide al menos un minuto medido: con 37 s salían 206 m/min

/** fetch que, si Pizarra está cerrada, lo dice en vez de «Failed to fetch»; y si contesta con error, trae su motivo y su código. */
async function pedir(path, opts = {}) {
  let r;
  try { r = await fetch(path, opts); }
  catch (e) {
    if (e.name === "AbortError") throw e;
    throw Object.assign(new Error("Pizarra no responde. Ábrela de nuevo y vuelve a intentarlo."), { caida: true });
  }
  if (r.ok) return r;
  const txt = await r.text().catch(() => "");
  throw Object.assign(new Error(txt && !/^\s*</.test(txt) ? txt : r.status === 404 ? "No se encuentra lo que se ha pedido" : "Pizarra no ha podido hacerlo"), { status: r.status });
}

/** Lo que se ve si una página de partido no puede abrirse. Nunca se queda en «Cargando…». */
function noAbre(e, sel = "main") {
  const main = document.querySelector(sel);
  if (!main) return;
  const que = e.caida ? "Pizarra no responde. Ábrela de nuevo y pulsa «Reintentar»." : e.status === 404 ? "No se encontró el partido o todavía no tiene datos."
    : "No se pudieron leer los datos de este partido.";
  main.innerHTML = `<div class="card" role="alert" style="padding:24px;grid-column:1/-1"><p style="margin:0 0 14px">${esc(que)}</p>
    <button class="btn primary" type="button">Reintentar</button> <a class="btn" href="index.html">Volver a la biblioteca</a></div>`;
  main.querySelector("button").onclick = () => location.reload();
  if (!e.caida && !e.status) console.error(e);
}

async function api(path, opts = {}) {
  const r = await pedir(path, opts);
  return r.headers.get("content-type")?.includes("json") ? r.json() : r.text();
}

/** Color de texto sobre un fondo dado: de blanco y casi negro, el que más contraste. */
function inkOn(hex) { return contrast(hex, "#ffffff") >= contrast(hex, "#0b0f0d") ? "#ffffff" : "#0b0f0d"; }

function _rgb(hex) { const n = parseInt(String(hex || "#000").slice(1), 16); return [(n >> 16) & 255, (n >> 8) & 255, n & 255]; }
function _lum([r, g, b]) {
  const f = (c) => { c /= 255; return c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4; };
  return 0.2126 * f(r) + 0.7152 * f(g) + 0.0722 * f(b);
}
function _hex(rgb) { return "#" + rgb.map((c) => Math.round(Math.max(0, Math.min(255, c))).toString(16).padStart(2, "0")).join(""); }

/** Contraste WCAG entre dos colores (1..21). */
function contrast(a, b) { const [x, y] = [_lum(_rgb(a)), _lum(_rgb(b))].sort((p, q) => q - p); return (x + 0.05) / (y + 0.05); }

/** El mismo color de equipo, ajustado para leerse sobre `bg` (contraste mínimo `min`): se mezcla con blanco
 *  sobre fondo oscuro o con negro sobre fondo claro, en pasos pequeños, para conservar el tono.
 *  Ej.: una equipación azul marino se aclara en la web oscura; una blanca se oscurece en el informe impreso. */
function readable(hex, bg = "#0a0f0d", min = 3) {
  const c = _rgb(hex), toward = _lum(_rgb(bg)) < 0.4 ? [255, 255, 255] : [40, 50, 46];
  for (let t = 0; t <= 1.0001; t += 0.05) {
    const m = _hex(c.map((v, i) => v + (toward[i] - v) * t));
    if (contrast(m, bg) >= min) return m;
  }
  return _hex(toward);
}

/** Siglas: "Real Murcia" -> "RM", "Equipación clara" -> "EC", "Alhama" -> "ALH". */
function initials(name) {
  if (!name) return "";
  const stop = new Set(["de", "del", "la", "el", "los", "las", "y"]);
  const words = name.trim().split(/\s+/).filter((w) => !stop.has(w.toLowerCase()));
  if (words.length === 1) return words[0].slice(0, 3).toUpperCase();
  return words.slice(0, 3).map((w) => w[0]).join("").toUpperCase();
}

/** Nombre de equipo y color para la clave "A"/"B" del partido. */
function teamInfo(match, key) {
  const t = match?.teams?.[key] || {};
  return {
    key,
    name: t.name || (key === "A" ? "Equipación clara" : "Equipación oscura"),
    short: t.short || initials(t.name) || key,
    color: t.color || DEFAULT_COLORS[key],           // color real de la equipación (escudos, puntos del minimapa)
    ui: readable(t.color || DEFAULT_COLORS[key]),     // para texto, barras y líneas sobre la interfaz oscura
    ink: readable(t.color || DEFAULT_COLORS[key], "#ffffff", 4.5),   // para texto, barras y líneas en el informe (papel)
  };
}

/** Etiqueta visible del jugador: nombre que puso el entrenador o la etiqueta automática. */
function playerName(match, label) {
  return match?.players?.[label] || label;
}

function toast(msg, ms = 2200) {
  document.querySelectorAll(".toast").forEach((t) => t.remove());   // un aviso nuevo sustituye al anterior
  const el = document.createElement("div");
  el.className = "toast"; el.setAttribute("role", "status"); el.textContent = msg;
  document.body.appendChild(el);
  setTimeout(() => el.remove(), ms);
}

function fitCanvas(c) {
  const dpr = window.devicePixelRatio || 1;
  const r = c.getBoundingClientRect();
  const w = Math.max(1, Math.round(r.width * dpr)), h = Math.max(1, Math.round(r.height * dpr));
  if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
  const ctx = c.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w: r.width, h: r.height };
}

/** Dibuja un campo 105x68 en el rectángulo dado y devuelve P(x_m, y_m) -> [px, py]. */
function drawPitch(ctx, x0, y0, w, h, opts = {}) {
  const sx = w / PITCH.L, sy = h / PITCH.W;
  const P = (x, y) => [x0 + x * sx, y0 + y * sy];
  const light = opts.theme === "light";
  for (let i = 0; i < 12; i++) {
    ctx.fillStyle = light ? (i % 2 ? "#e7efe9" : "#eef4f0") : (i % 2 ? "#14532d" : "#166534");
    ctx.fillRect(x0 + (w / 12) * i, y0, w / 12 + 1, h);
  }
  if (opts.dim) { ctx.fillStyle = "rgba(0,0,0,.28)"; ctx.fillRect(x0, y0, w, h); }
  ctx.strokeStyle = light ? "rgba(30,60,45,.45)" : "rgba(255,255,255,.75)";
  ctx.lineWidth = Math.max(1, w / 500);
  const rect = (x, y, rw, rh) => { const [a, b] = P(x, y); ctx.strokeRect(a, b, rw * sx, rh * sy); };
  rect(0, 0, PITCH.L, PITCH.W);
  ctx.beginPath(); ctx.moveTo(...P(PITCH.L / 2, 0)); ctx.lineTo(...P(PITCH.L / 2, PITCH.W)); ctx.stroke();
  ctx.beginPath(); ctx.ellipse(...P(PITCH.L / 2, PITCH.W / 2), PITCH.R * sx, PITCH.R * sy, 0, 0, Math.PI * 2); ctx.stroke();
  const { pbW, pbD, gbW, gbD } = PITCH;
  rect(0, (PITCH.W - pbW) / 2, pbD, pbW); rect(PITCH.L - pbD, (PITCH.W - pbW) / 2, pbD, pbW);
  if (gbD > 0 && gbW > 0) { rect(0, (PITCH.W - gbW) / 2, gbD, gbW); rect(PITCH.L - gbD, (PITCH.W - gbW) / 2, gbD, gbW); }
  const arc = (cx, a0, a1) => { ctx.beginPath(); ctx.ellipse(...P(cx, PITCH.W / 2), PITCH.R * sx, PITCH.R * sy, 0, a0, a1); ctx.stroke(); };
  const da = Math.acos(Math.min(1, (pbD - PITCH.spot) / PITCH.R));         // arco del área (la "media luna")
  if (pbD > PITCH.spot) { arc(PITCH.spot, -da, da); arc(PITCH.L - PITCH.spot, Math.PI - da, Math.PI + da); }
  ctx.fillStyle = ctx.strokeStyle;
  for (const [x, y] of [[PITCH.L / 2, PITCH.W / 2], [PITCH.spot, PITCH.W / 2], [PITCH.L - PITCH.spot, PITCH.W / 2]]) {
    ctx.beginPath(); ctx.arc(...P(x, y), Math.max(1.5, w / 300), 0, Math.PI * 2); ctx.fill();
  }
  return P;
}

function hull(points) {
  if (points.length < 3) return points;
  const p = points.slice().sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const cross = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const lower = [], upper = [];
  for (const q of p) { while (lower.length >= 2 && cross(lower.at(-2), lower.at(-1), q) <= 0) lower.pop(); lower.push(q); }
  for (const q of p.reverse()) { while (upper.length >= 2 && cross(upper.at(-2), upper.at(-1), q) <= 0) upper.pop(); upper.push(q); }
  return lower.slice(0, -1).concat(upper.slice(0, -1));
}

// ---------- geometría: homografías y líneas del campo ----------
/** Aplica H (3x3, array de 9) a (x, y). El signo de H es arbitrario: si se pasa `sign`, solo se
 *  aceptan puntos con w de ese signo (los que quedan delante de la cámara); si no, cualquiera. */
function homApply(H, x, y, sign = 0) {
  const w = H[6] * x + H[7] * y + H[8];
  if (Math.abs(w) < 1e-12 || (sign && w * sign <= 0)) return null;
  return [(H[0] * x + H[1] * y + H[2]) / w, (H[3] * x + H[4] * y + H[5]) / w];
}
function homInv(H) {
  const [a, b, c, d, e, f, g, h, i] = H;
  const A = e * i - f * h, B = -(d * i - f * g), C = d * h - e * g;
  const det = a * A + b * B + c * C;
  if (Math.abs(det) < 1e-12) return null;
  const inv = [A, -(b * i - c * h), b * f - c * e, B, a * i - c * g, -(a * f - c * d), C, -(a * h - b * g), a * e - b * d];
  return inv.map((v) => v / det);
}
/** Homografía de mínimos cuadrados src->dst (>= 4 pares [[x,y],[X,Y]]), con h33 = 1. */
function homSolve(pairs) {
  if (pairs.length < 4) return null;
  // normalización (Hartley) para estabilidad numérica
  const norm = (pts) => {
    const mx = pts.reduce((s, p) => s + p[0], 0) / pts.length, my = pts.reduce((s, p) => s + p[1], 0) / pts.length;
    const d = pts.reduce((s, p) => s + Math.hypot(p[0] - mx, p[1] - my), 0) / pts.length || 1;
    const k = Math.SQRT2 / d;
    return [k, 0, -k * mx, 0, k, -k * my, 0, 0, 1];
  };
  // Un destino con NaN en X o en Y es un punto sobre una línea conocida: aporta solo una ecuación
  const fullDst = pairs.map((p) => p[1]).filter((t) => !Number.isNaN(t[0]) && !Number.isNaN(t[1]));
  const neq = pairs.reduce((s, [, t]) => s + !Number.isNaN(t[0]) + !Number.isNaN(t[1]), 0);
  if (neq < 8) return null;
  const Ts = norm(pairs.map((p) => p[0]));
  const Td = fullDst.length >= 2 ? norm(fullDst) : [2 / PITCH.L, 0, -1, 0, 2 / PITCH.W, -1, 0, 0, 1];
  const N = Array.from({ length: 8 }, () => new Array(9).fill(0));
  const addRow = (r, b) => { for (let i = 0; i < 8; i++) { for (let j = 0; j < 8; j++) N[i][j] += r[i] * r[j]; N[i][8] += r[i] * b; } };
  for (const [s, t] of pairs) {
    const [x, y] = homApply(Ts, s[0], s[1]);
    const X = Number.isNaN(t[0]) ? NaN : Td[0] * t[0] + Td[2], Y = Number.isNaN(t[1]) ? NaN : Td[4] * t[1] + Td[5];
    if (!Number.isNaN(X)) addRow([x, y, 1, 0, 0, 0, -x * X, -y * X], X);
    if (!Number.isNaN(Y)) addRow([0, 0, 0, x, y, 1, -x * Y, -y * Y], Y);
  }
  for (let c = 0; c < 8; c++) {           // eliminación gaussiana con pivote
    let p = c; for (let r = c + 1; r < 8; r++) if (Math.abs(N[r][c]) > Math.abs(N[p][c])) p = r;
    if (Math.abs(N[p][c]) < 1e-12) return null;
    [N[c], N[p]] = [N[p], N[c]];
    for (let r = 0; r < 8; r++) if (r !== c) { const f = N[r][c] / N[c][c]; for (let k = c; k < 9; k++) N[r][k] -= f * N[c][k]; }
  }
  const h = N.map((row, i) => row[8] / row[i]).concat(1);
  const mul = (A, B) => [0, 1, 2].flatMap((r) => [0, 1, 2].map((cc) => A[r * 3] * B[cc] + A[r * 3 + 1] * B[3 + cc] + A[r * 3 + 2] * B[6 + cc]));
  const Hn = mul(mul(homInv(Td), h), Ts);
  return Hn.map((v) => v / Hn[8]);
}
/** Líneas del campo del partido (perfil; 105 x 68 por defecto) como polilíneas en metros. */
function pitchLines() {
  const { L, W, R, pbW, pbD, gbW, gbD, spot } = PITCH, lines = [];
  const circle = (cx, cy, a0, a1, n = 48) => Array.from({ length: n + 1 }, (_, i) => { const a = a0 + (a1 - a0) * i / n; return [cx + R * Math.cos(a), cy + R * Math.sin(a)]; });
  lines.push([[0, 0], [L, 0], [L, W], [0, W], [0, 0]], [[L / 2, 0], [L / 2, W]], circle(L / 2, W / 2, 0, 2 * Math.PI, 64));
  for (const [x0, s] of [[0, 1], [L, -1]]) {
    const pb = (W - pbW) / 2, ga = (W - gbW) / 2;
    lines.push([[x0, pb], [x0 + s * pbD, pb], [x0 + s * pbD, W - pb], [x0, W - pb]]);
    if (gbD > 0 && gbW > 0) lines.push([[x0, ga], [x0 + s * gbD, ga], [x0 + s * gbD, W - ga], [x0, W - ga]]);
    if (pbD > spot) {
      const ang = Math.acos((pbD - spot) / R), cx = x0 + s * spot;
      lines.push(s > 0 ? circle(cx, W / 2, -ang, ang, 24) : circle(cx, W / 2, Math.PI - ang, Math.PI + ang, 24));
    }
  }
  return lines;
}
/** Dibuja las líneas del campo en un canvas de imagen dado H campo->imagen (en píxeles del vídeo). */
function drawPitchOnImage(ctx, Hpi, scale, style = {}) {
  // signo de "delante de la cámara": el del centro de la imagen llevado al campo y de vuelta
  const Hip = homInv(Hpi);
  const iw = style.imgW || 1920, ih = style.imgH || 1080;
  const q = Hip && homApply(Hip, iw / 2, ih * 0.75);
  if (!q) return;
  const sgn = Math.sign(Hpi[6] * q[0] + Hpi[7] * q[1] + Hpi[8]) || 1;
  ctx.save();
  ctx.strokeStyle = style.color || "rgba(159,232,112,.9)"; ctx.lineWidth = style.width || 2;
  if (style.dash) ctx.setLineDash(style.dash);
  for (const line of pitchLines()) {
    // densificar para que las rectas se vean bien con perspectiva
    let prev = null;
    ctx.beginPath();
    for (let i = 0; i < line.length; i++) {
      const steps = i === 0 ? 1 : 12;
      for (let k = 1; k <= steps; k++) {
        const a = i === 0 ? line[0] : [line[i - 1][0] + (line[i][0] - line[i - 1][0]) * k / steps, line[i - 1][1] + (line[i][1] - line[i - 1][1]) * k / steps];
        const p = homApply(Hpi, a[0], a[1], sgn);
        if (!p || Math.abs(p[0]) > 2e4 || Math.abs(p[1]) > 2e4) { prev = null; continue; }
        if (prev) ctx.lineTo(p[0] * scale, p[1] * scale); else ctx.moveTo(p[0] * scale, p[1] * scale);
        prev = p;
      }
    }
    ctx.stroke();
  }
  ctx.restore();
}

/** Tipos de momento táctico: nombre y texto explicativo (los datos vienen de analytics/tactics.py). */
const MOMENT_TYPES = {
  bloque_largo: { title: "Equipo partido", kind: "fallo" },
  linea_desalineada: { title: "Línea desalineada", kind: "fallo" },
  hueco_centrales: { title: "Hueco entre centrales", kind: "fallo" },
  inferioridad_balon: { title: "Inferioridad junto al balón", kind: "fallo" },
  salida_sin_apoyos: { title: "Salida sin apoyos", kind: "fallo" },
  ataque_estrecho: { title: "Ataque estrecho", kind: "fallo" },
  sin_presion: { title: "Pérdida sin presión", kind: "fallo" },
  repliegue_lento: { title: "Repliegue lento", kind: "fallo" },
  presion_inmediata: { title: "Presión tras pérdida", kind: "acierto" },
};

function momentText(m, nameFn0) {
  // sin nombre de plantilla, el puesto que ocupaba en ese momento ("Lateral izquierdo") en vez del identificador
  const nameFn = (l) => { const n = nameFn0(l); return (!n || n === l) && m.player_roles?.[l] ? m.player_roles[l] : n; };
  const p = (i) => esc(nameFn(m.players[i] ?? "?"));
  const x = m.extra || {};
  switch (m.type) {
    case "bloque_largo": return `${fmt(m.value)} m entre la línea más retrasada y la más adelantada sin balón (referencia: ${fmt(x.umbral)} m).`;
    case "linea_desalineada": return `Escalón de ${fmt(m.value)} m en la última línea. ${p(0)} queda descolgado respecto a ${m.players.slice(1).map((l) => esc(nameFn(l))).join(", ") || "sus compañeros"}.`;
    case "hueco_centrales": return `Hueco de ${fmt(m.value)} m entre los centrales ${p(0)} y ${p(1)} con el balón en campo propio.`;
    case "inferioridad_balon": return `Defendiendo en campo propio: ${x.atacantes} rivales contra ${x.defensores} defensores a menos de ${fmt(x.radio)} m del balón.`;
    case "salida_sin_apoyos": {
      const apoyo = x.defensores === 0 ? "ningún compañero" : `${x.defensores < x.atacantes ? "solo " : ""}${x.defensores} compañero${x.defensores === 1 ? "" : "s"}`;
      return `Con el balón en campo propio: ${x.atacantes} rivales presionando y ${apoyo} a menos de ${fmt(x.radio)} m para apoyar.`;
    }
    case "ataque_estrecho": return `Ataque con solo ${fmt(m.value)} m de anchura durante ${fmt(m.dur, 1)} s.`;
    case "sin_presion": return `Tras la pérdida de ${p(0)}, ${m.value <= 0 ? "ningún compañero" : "solo un compañero"} a menos de ${fmt(x.radio)} m del balón en los ${fmt(x.ventana)} s siguientes.`;
    case "presion_inmediata": return `${fmt(m.value)} jugadores a menos de ${fmt(x.radio)} m del balón en los ${fmt(x.ventana)} s siguientes a la pérdida de ${esc(nameFn(x.pierde || "?"))}.`;
    case "repliegue_lento": return x.logrado
      ? `${fmt(m.value, 1)} s hasta tener ${x.jugadores} jugadores por detrás del balón tras la pérdida de ${p(0)}.`
      : `En ${fmt(x.ventana)} s no hubo ${x.jugadores} jugadores por detrás del balón tras la pérdida de ${p(0)}.`;
    default: return "";
  }
}

/** Menú de un partido: el mismo en todas sus páginas. */
function matchNav(id, active) {
  document.getElementById("navExtra").innerHTML = [["partido", "Análisis"], ["calibrar", "Calibrar"], ["informe", "Informe"],
    ["equipos", "Equipos"], ["evolucion", "Cuaderno técnico"]].map(([p, t]) =>
    `<a${p === active ? ' class="active" aria-current="page"' : ""} href="${p}.html?id=${encodeURIComponent(id)}">${t}</a>`).join("");
  const nav = document.getElementById("navExtra"), a = nav.querySelector(".active");
  if (a && nav.scrollWidth > nav.clientWidth) nav.scrollLeft = a.offsetLeft - nav.offsetLeft - 24;   // en el móvil, que se vea dónde estás
}
/** Menú de las páginas que no son de un partido. La edición pública no lleva las experimentales. */
function libraryNav(active) {
  document.getElementById("navExtra").innerHTML = [["index", "Partidos"], ["evolucion", "Cuaderno técnico"],
    ...(window.PIZARRA_EDITION === "public" ? [] : [["previa", "Previa"]]), ...(active === "revisar" ? [["revisar", "Dataset de calibración"]] : [])].map(([p, t]) =>
    `<a${p === active ? ' class="active" aria-current="page"' : ""} href="${p}.html">${t}</a>`).join("");
}

/** Cabecera común. active: "library" | "match" | "report" */
function renderTopbar(active, crumbs = []) {
  const el = document.querySelector(".topbar");
  el.innerHTML = `
    <a class="brand" href="index.html"><img src="assets/logo.svg" alt="">Pizarra<small>análisis de partidos</small></a>
    ${crumbs.length ? `<nav class="crumbs"><span class="sep">/</span>${crumbs.map((c, i) =>
      c.href ? `<a href="${c.href}">${esc(c.text)}</a><span class="sep">/</span>` : `<span class="here">${esc(c.text)}</span>`).join("")}</nav>` : ""}
    <div class="spacer"></div>
    <nav class="nav-links" id="navExtra"></nav>`;
}

// App de escritorio (Pizarra.app): los enlaces de fuera se abren en el navegador del sistema, no dentro de la app
document.addEventListener("click", (e) => {
  const a = e.target.closest?.("a[href]");
  if (!a || !window.pywebview?.api?.open_external) return;
  const href = a.href;
  if (/^https?:\/\//.test(href) && new URL(href).host !== location.host) {
    e.preventDefault(); window.pywebview.api.open_external(href);
  }
});

// ---------- ritmo del equipo: una sola cuenta para el análisis y el informe ----------
// Con menos de 10 minutos-jugador de velocidad fiable no es representativo. Y una media de equipo por encima de
// TEAM_MPM_MAX no es humana (un partido profesional ronda los 105-120 m/min): es la calibración o que la cámara solo
// enseña a los que corren. En los dos casos no se da cifra.
const TEAM_SPEED_MIN_S = 600, TEAM_MPM_MAX = 140;
function teamPace(dist, hi, sprints, vsecs) {
  const mpm = vsecs > 0 ? (dist / vsecs) * 60 : null;
  const why = vsecs < TEAM_SPEED_MIN_S ? "pocos" : mpm > TEAM_MPM_MAX ? "inverosimil" : null;
  return why ? { mpm: null, hi90: null, spr90: null, paceWhy: why }
    : { mpm, hi90: (hi / vsecs) * 5400, spr90: (sprints / vsecs) * 5400, paceWhy: null };
}
/** Un jugador sin m/min: le falta un minuto de velocidad bien medida (MIN_PLAYER_SPEED_S). */
const MPM_WHY = "Hace falta al menos 1 minuto de velocidad bien medida";
/** Por qué no se dan los metros por minuto, la alta intensidad y los sprints de un equipo (null si se dan). */
const paceWhyNote = (why) => why === "pocos" ? "sin 10 minutos-jugador de velocidad medida"
  : why === "inverosimil" ? "la velocidad medida no es creíble (el campo resbala)" : null;
// Con tan poco tiempo, «0,08 km» no es la distancia del equipo: es que no se ha podido medir.
const teamKm = (t) => (t.paceWhy === "pocos" ? null : t.dist / 1000);
// La posesión se reparte solo sobre el tiempo con dueño conocido: siempre se dice cuánto es
function possessionShare(poss, tracks) {
  let n = 0;
  for (const i of poss) if (i >= 0 && (tracks[i].team === "A" || tracks[i].team === "B")) n++;
  return poss.length ? n / poss.length : 0;
}
/** ¿Se puede repartir la posesión entre equipos? Igual en todas las páginas (y en analytics/posesion.py). */
const teamsDoubtful = (meta, match) => meta?.team_relabel?.agree < 0.5 && !match?.teams_checked;
const teamsNote = (id) => `<b>Las equipaciones se distinguen mal en este vídeo.</b> No se enseña la posesión, y los pases, la distancia y las demás cifras por equipo pueden estar mal repartidas. <a href="equipos.html?id=${encodeURIComponent(id)}">Revisar los equipos</a>`;
/** Equipaciones casi iguales (blanco contra amarillo claro): las cifras salen, pero con el aviso. analytics/equipos.py lo mide. */
const kitsAlike = (meta, match) => !!meta?.team_split?.parecidas && !match?.teams_checked;
const kitsAlikeNote = (id) => `<b>Las dos equipaciones se parecen mucho en este vídeo.</b> Algún jugador puede contar para el otro equipo. <a href="equipos.html?id=${encodeURIComponent(id)}">Revisar los equipos</a>`;
const possessionNote = (share) => `sobre el ${fmt(100 * share)} % del tiempo`;

/** Un reparto de posesión sale al menos del 10 % del tiempo: un «16 – 84» puede venir de 7 segundos en 10 minutos. */
const POSS_MIN = 0.1;
const possShown = (share, doubtful) => !doubtful && share >= POSS_MIN;
/** Pases y pérdidas contados: con menos del 10 % del tiempo con dueño no se dan (un «0 pases» sería falso). */
const passCount = (n, share) => (share >= POSS_MIN ? n : null);
/** Anchura y profundidad medias: igual, desde el 10 % del tiempo (unos segundos no son la forma de un equipo). */
const formaConBase = (width, depth, share) => (share >= POSS_MIN ? { width, depth } : { width: null, depth: null });
/** Dominio, entradas, presión y pases salen del tiempo en que se sabe quién tiene el balón. Con menos de la mitad del
 * vídeo, o sin distinguir bien los equipos, no se enseñan: un «82 %» puede salir de unos segundos (analytics/posesion.py). */
const STYLE_MIN = 0.5;
const styleShown = (share, doubtful) => !doubtful && share >= STYLE_MIN;
const styleNote = (share, doubtful) => styleShown(share, doubtful)
  ? `Dominio territorial, entradas, presión y tipos de pase: ${possessionNote(share)}, el que tiene balón asignado.`
  : doubtful ? "No se enseñan el dominio territorial, las entradas, la presión ni los tipos de pase: las equipaciones se distinguen mal."
    : `No se enseñan el dominio territorial, las entradas, la presión ni los tipos de pase: solo se sabe quién tiene el balón el ${fmt(100 * share)} % del tiempo, y hace falta la mitad.`;

/** Sobre qué parte del tramo salen la anchura y la profundidad de cada equipo (M-07). */
const shapeNote = (nameA, shareA, nameB, shareB) =>
  `Anchura y profundidad sobre el ${fmt(100 * shareA)} % del tiempo (${nameA}) y el ${fmt(100 * shareB)} % (${nameB}). Solo cuentan los jugadores a la vista.`;

/** Fila «Espacio» de las comparativas y su explicación; null si no se puede calcular (espacio.js). */
function spaceRow(d, match, fa, fb) {
  const e = teamsDoubtful(d.meta, match) ? null : Espacio.media(d, fa, fb, { L: PITCH.L, W: PITCH.W, inv: homInv, descanso: d.roles?.halftime_frame ?? null });
  return e && { A: e.A, B: e.B, parte: e.parte, zonas: e.zonas, note: `Espacio (beta): a qué parte del campo llegaría antes cada equipo. Media ${possessionNote(e.parte)}, solo lo que ve la cámara.` };
}

/** Quién domina una zona. Con vídeo, cada zona falla unos 6 puntos (hasta 18, tools/medir_espacio.py): por debajo de 60 % es
 *  «igualada» y la cifra va de 5 en 5. */
function zonaDe(z) {
  if (!z) return null;
  const x = Math.max(z.A, 100 - z.A), pct = 5 * Math.round(x / 5);
  return { k: x < 60 ? null : z.A >= 50 ? "A" : "B", pct };
}
const hexConAlfa = (h, a) => h + Math.round(255 * a).toString(16).padStart(2, "0");
/** Mapa de dominio: el campo en 18 zonas. enlace(f): dirección del vídeo en ese fotograma (informe); sin él, botones (análisis). */
function pintarZonas(el, zonas, match, { papel = false, mini = false, enlace = null } = {}) {
  const tr = window.t || String, info = { A: teamInfo(match, "A"), B: teamInfo(match, "B") };
  el.classList.add("zonas"); el.classList.toggle("papel", papel); el.classList.toggle("mini", mini);
  el.innerHTML = `<canvas aria-hidden="true"></canvas><div class="zonas-g">${zonas.map((z, i) => {
    const q = zonaDe(z), t = q?.k && info[q.k], ms = q?.k && z[q.k === "A" ? "masA" : "masB"];
    const donde = tr("Zona {0}").replace("{0}", i + 1);
    const txt = !q ? tr("sin datos suficientes") : t ? `${esc(t.name)} ${q.pct} %` : tr("igualada");
    const fondo = t ? "background:" + hexConAlfa(papel ? t.ink : t.ui, Math.min(0.8, 0.25 + 0.015 * (q.pct - 55))) : "";
    const dentro = !q ? "" : t ? `<b>${esc(t.short)}</b><span>${q.pct} %</span>` : `<span>=</span>`;
    const at = `class="zona${q ? "" : " vacia"}" style="${fondo}" title="${donde}: ${txt}" aria-label="${donde}: ${txt}"`;
    return ms?.length && !mini ? (enlace ? `<a ${at} href="${enlace(ms[0])}">${dentro}</a>` : `<button type="button" ${at} data-z="${i}">${dentro}</button>`)
      : `<div role="img" ${at}>${dentro}</div>`;
  }).join("")}</div>`;
  const c = el.querySelector("canvas"); c.width = 1050; c.height = Math.round(1050 * PITCH.W / PITCH.L);
  el.style.aspectRatio = `${PITCH.L} / ${PITCH.W}`;
  drawPitch(c.getContext("2d"), 0, 0, c.width, c.height, papel ? { theme: "light" } : { dim: true });
}
/** Tramos de 15 min de vídeo; ninguno si el vídeo no llega a 20 min (el resto corto se une al último). */
function tramos15(n, fps) {
  const min = n / fps / 60;
  if (min < 20) return [];
  const k = Math.max(2, Math.round(min / 15));
  return Array.from({ length: k }, (_, i) => ({ fa: Math.round(i * 900 * fps), fb: i === k - 1 ? n - 1 : Math.round((i + 1) * 900 * fps) - 1,
    txt: `${i * 15}–${i === k - 1 ? Math.round(min) : (i + 1) * 15} min` }));
}

// ---------- fiabilidad de cada cifra (regla del producto: ninguna cifra sin su fiabilidad) ----------
// «beta»: cifra en pruebas, aún sin certificado (comparación con GPS o etiquetado). Las de equipo pasan a beta solo
// si el campo se reconoce en menos de la mitad del vídeo; las de cada jugador son beta hasta tener el examen con GPS.
function dataShare(meta) {
  const g = meta?.calibration_gate?.valid_share;
  return g == null ? (meta?.homography_coverage ?? null) : g * (meta?.camera_position?.kept_share ?? 1);
}
function betaTag(kind, meta) {
  const s = dataShare(meta), pct = s == null ? null : Math.round(100 * s);
  const where = pct == null ? "" : ` Hay datos en el ${pct} % del vídeo (donde el campo se reconoce bien).`;
  if (kind === "team" && (s == null || s >= 0.5)) return "";
  const txt = kind === "team"
    ? `Cifra en pruebas: el campo solo se reconoce en el ${pct} % del vídeo, así que puede no representar el partido entero.`
    : `Cifra en pruebas: aún no está comparada con GPS, su error no está medido.${where} Un jugador puede salir partido en varios tramos.`;
  return ` <span class="beta-tag" tabindex="0" title="${txt.replace(/"/g, "&quot;")}">beta</span>`;
}

// Validación cruzada: el punto examinado no participa en el ajuste.
function independentErrors(pairs) {
  const errors = [];
  pairs.forEach(([[x,y],dst],i)=>{
    const H = homSolve(pairs.filter((_,j)=>i!==j));
    if (!H || !H.every(Number.isFinite)) return;
    const point = homApply(H,x,y);
    if (!point || !point.every(Number.isFinite)) return;
    const delta = dst.map((v,k)=>Number.isFinite(v) ? point[k]-v : 0);
    errors.push(Math.hypot(...delta));
  });
  return errors;
}

// Comparación geométrica sobre detecciones originales. Las distancias son
// diferencias de proyección en la plantilla, no errores contra una verdad externa.
function comparePlayerFeet(boxes, tracks, matrices, meta) {
  const [length, width] = meta.pitch_m;
  const pairs = [];
  let outside = 0, missing = 0;
  const counts = new Map();
  for (const [id] of boxes) counts.set(id, (counts.get(id) || 0) + 1);
  function project(H, x, y) {
    const sign = Math.sign(H[6]*meta.width/2 + H[7]*meta.height*.75 + H[8]);
    const q = sign && homApply(H,x,y,sign);
    return q && q.every(Number.isFinite) ? q : null;
  }
  for (const [id,x1,y1,x2,y2] of boxes) {
    const track = tracks[id];
    if (track?.role === "referee") continue;
    if (!Number.isInteger(id) || id<0 || !["player","goalkeeper"].includes(track?.role) ||
        counts.get(id)!==1 || ![x1,y1,x2,y2].every(Number.isFinite) ||
        x2<=x1 || y2<=y1 || y2>=meta.height-1 || x1<0 || x2>meta.width) {
      missing++;
      continue;
    }
    const foot = [(x1+x2)/2,y2];
    const current = project(matrices.current,...foot);
    const robust = project(matrices.robust,...foot);
    if (!current || !robust || [current,robust].some(([x,y])=>x<0||y<0||x>length||y>width)) {
      outside++;
      continue;
    }
    pairs.push({id,foot,current,robust,delta:Math.hypot(current[0]-robust[0],current[1]-robust[1])});
  }
  pairs.sort((a,b)=>b.delta-a.delta);
  return {pairs,outside,missing};
}
