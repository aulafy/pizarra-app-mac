"use strict";
/* Informe del partido (página clara e imprimible). Requiere common.js. */

const R = { id: qs("id"), match: null, data: null, fps: 25, n: 0, team: null, stats: null };

const T = (k) => teamInfo(R.match, k);
const other = (k) => (k === "A" ? "B" : "A");
const nameOf = (t) => R.match?.players?.[t.label] || t.pname || t.label;

function hexA(hex, a) {
  const n = parseInt(hex.slice(1), 16);
  return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${a})`;
}

// ---------- cálculo para todo el partido ----------
function computeStats() {
  const d = R.data, poss = d.possession;
  const players = d.tracks.map((t, i) => {
    const last = t.x.length - 1;
    let top = null, frames = 0, run = 0, sx = 0, sy = 0;
    for (let k = 0; k <= last; k++) {
      if (t.v1[k] != null && (top == null || t.v1[k] > top)) top = t.v1[k];
      if (t.x[k] != null) { frames++; sx += t.x[k]; sy += t.y[k]; }
      if (t.v[k] != null) run++;                    // velocidad fiable (calibración que no resbala)
    }
    let touches = 0;
    for (let f = 0; f < R.n; f++) if (poss[f] === i && poss[f - 1] !== i) touches++;
    const ev = d.events.filter((e) => e.src === i);
    const secs = frames / R.fps, vsecs = run / R.fps, dist = t.cd[last] ?? 0;
    return { i, t, dist, hi: t.hi[last] ?? 0, top, sprints: t.sprints.length, secs, vsecs,
      mpm: vsecs >= 30 ? (dist / vsecs) * 60 : null, touches,
      passes: ev.filter((e) => e.type === "pass").length, attempts: ev.length,
      avg: frames ? [sx / frames, sy / frames] : null };
  });
  const dataFrames = d.shape.filter((s) => s && (s.A || s.B)).length;
  const team = (k) => {
    const ps = players.filter((p) => p.t.team === k && p.t.role !== "referee");
    const shapes = d.shape.map((s) => s[k]).filter(Boolean);
    const avg = (j) => (shapes.length ? shapes.reduce((a, s) => a + s[j], 0) / shapes.length : null);
    const secs = ps.reduce((a, p) => a + p.secs, 0), dist = ps.reduce((a, p) => a + p.dist, 0);
    const vsecs = ps.reduce((a, p) => a + p.vsecs, 0);
    return {
      dist, hi: ps.reduce((a, p) => a + p.hi, 0), sprints: ps.reduce((a, p) => a + p.sprints, 0),
      // por jugador y 90 minutos medidos: comparable aunque la cámara enseñe más a un equipo que al otro; con menos de
      // 10 minutos-jugador de velocidad fiable no es representativo y no se da cifra
      mpm: vsecs >= 600 ? (dist / vsecs) * 60 : null,
      hi90: vsecs >= 600 ? (ps.reduce((a, p) => a + p.hi, 0) / vsecs) * 5400 : null,
      spr90: vsecs >= 600 ? (ps.reduce((a, p) => a + p.sprints, 0) / vsecs) * 5400 : null,
      // jugadores a la vista de media en los fotogramas con datos (no en primeros planos ni repeticiones)
      onscreen: dataFrames ? secs / (dataFrames / R.fps) : null,
      top: Math.max(...ps.map((p) => p.top ?? 0)),
      passes: d.events.filter((e) => e.team === k && e.type === "pass").length,
      turnovers: d.events.filter((e) => e.team === k && e.type === "turnover").length,
      width: avg(0), depth: avg(1),
    };
  };
  let pa = 0, pb = 0;
  for (const i of poss) { if (i < 0) continue; if (d.tracks[i].team === "A") pa++; else if (d.tracks[i].team === "B") pb++; }
  const possA = pa + pb ? (100 * pa) / (pa + pb) : null;
  return { players, A: team("A"), B: team("B"), poss: { A: possA, B: possA == null ? null : 100 - possA } };
}

// nombre del jugador del puesto: el del entrenador o el de la alineación de la retransmisión
const roleName = (k, role) => R.match.role_names?.[k]?.[role] || R.data.roles?.[k]?.lineup_names?.[role] || "";
// etiqueta del círculo del puesto: el dorsal si el nombre empieza por él ("11 Salah"), si no la abreviatura
const roleLabel = (k, role) => (roleName(k, role).match(/^(\d{1,2})\b/) || [])[1] || ROLE_ABBR[role] || "";

// ---------- cabecera ----------
function renderHead() {
  const m = R.match, A = T("A"), B = T("B"), s = R.stats;
  $("rMeta").innerHTML = [m.competition, m.matchday ? `Jornada ${m.matchday}` : null, m.date ? fmtDate(m.date) : null, m.venue]
    .filter(Boolean).map(esc).join(" · ") || (m.demo ? "Clip de demostración" : "");
  const team = (t, right) => `<div class="r-team ${right ? "right" : ""}">
      <div class="crest" style="background:${t.color};color:${inkOn(t.color)};box-shadow:inset 0 0 0 1px rgba(0,0,0,.12)">${esc(t.short)}</div>
      <div><div class="tn">${esc(t.name)}</div>${m.our === t.key ? '<span class="our">TU EQUIPO</span>' : ""}</div></div>`;
  // con marcador en pantalla: resultado al final del vídeo y tramo del partido (reloj) analizado
  const sb = R.data.meta?.scoreboard, sl = sb?.score || [];
  const c0 = matchClock(R.data.meta, 0), c1 = matchClock(R.data.meta, R.n / R.fps);
  const span = c0 != null && c1 != null ? `min ${mmss(c0)}–${mmss(c1)}` : `${mmss(R.n / R.fps)} analizados`;
  let big = s.poss.A != null ? `${fmt(s.poss.A)}–${fmt(s.poss.B)}` : "—", lbl = `posesión % · ${span}`;
  if (sl.length) {
    const [l, r] = sl[sl.length - 1].score, [ga, gb] = sb.left_is === "B" ? [r, l] : [l, r];
    big = `${ga}–${gb}`;
    lbl = `marcador · posesión ${s.poss.A != null ? `${fmt(s.poss.A)}–${fmt(s.poss.B)} %` : "—"} · ${span}`;
  } else if (m.result) {                                 // resultado final introducido (sin marcador en el vídeo)
    big = `${m.result.A}–${m.result.B}`;
    lbl = `resultado final · posesión ${s.poss.A != null ? `${fmt(s.poss.A)}–${fmt(s.poss.B)} %` : "—"} · ${span}`;
  }
  $("rTeams").innerHTML = `${team(A)}<div class="r-vs"><div class="big">${big}</div>
    <div class="lbl">${lbl}</div></div>${team(B, true)}`;
}

function renderKpis() {
  const k = R.team, s = R.stats, me = s[k], op = s[other(k)];
  const items = [
    ["Posesión", s.poss[k], s.poss[other(k)], 0, "%"],
    ["Metros por minuto", me.mpm, op.mpm, 0, ""],
    ["Alta int. por jugador / 90'", me.hi90, op.hi90, 0, "m"],
    ["Sprints por jugador / 90'", me.spr90, op.spr90, 1, ""],
    ["Pases", me.passes, op.passes, 0, ""],
    ["Pérdidas", me.turnovers, op.turnovers, 0, ""],
    ["Anchura media", me.width, op.width, 1, "m"],
    ["Profundidad media", me.depth, op.depth, 1, "m"],
  ];
  $("kpis").innerHTML = items.map(([l, a, b, d, u]) => `<div class="kpi"><div class="l">${l}</div>
    <div class="v">${fmt(a, d)}${a != null && u ? ` <small>${u}</small>` : ""}</div>
    <div class="vs">Rival: ${fmt(b, d)}${b != null && u ? ` ${u}` : ""}</div></div>`).join("");
}

function renderCompare() {
  const s = R.stats, A = T("A"), B = T("B");
  const rows = [
    ["Posesión", s.poss.A, s.poss.B, 0, " %", 1],
    ["Metros por minuto", s.A.mpm, s.B.mpm, 0, "", 1], ["Alta int. por jugador / 90'", s.A.hi90, s.B.hi90, 0, " m", 1],
    ["Sprints por jugador / 90'", s.A.spr90, s.B.spr90, 1, "", 1], ["Velocidad punta", s.A.top, s.B.top, 1, " km/h", 1],
    ["Distancia medida (en pantalla)", s.A.dist / 1000, s.B.dist / 1000, 2, " km", 0],
    ["Jugadores a la vista (media, con datos)", s.A.onscreen, s.B.onscreen, 1, "", 0],
    ["Pases", s.A.passes, s.B.passes, 0, "", 1], ["Pérdidas", s.A.turnovers, s.B.turnovers, 0, "", -1],
    ["Anchura media", s.A.width, s.B.width, 1, " m", 0], ["Profundidad media", s.A.depth, s.B.depth, 1, " m", 0],
  ];
  const TS = R.data.team_style || {}, RL = R.data.roles || {};
  if (TS.A && TS.B) rows.push(["Dominio territorial", TS.A.field_tilt_pct, TS.B.field_tilt_pct, 0, " %", 1],
    ["Entradas al último tercio", TS.A.final_third_entries, TS.B.final_third_entries, 0, "", 1],
    ["Entradas al área", TS.A.box_entries, TS.B.box_entries, 0, "", 1],
    ["Presión al poseedor (< 3 m)", TS.A.press_share_pct, TS.B.press_share_pct, 0, " %", 1]);
  const PA = TS.A?.passing, PB = TS.B?.passing;
  if (PA && PB) rows.push(["Pases progresivos", PA.progressive, PB.progressive, 0, "", 1],
    ["Pases al último tercio", PA.into_final_third, PB.into_final_third, 0, "", 1],
    ["Pases al área", PA.into_box, PB.into_box, 0, "", 1],
    ["Pases hacia delante", PA.forward_pct, PB.forward_pct, 0, " %", 0],
    ["Longitud media del pase", PA.mean_length_m, PB.mean_length_m, 1, " m", 0]);
  if (RL.A?.available && RL.B?.available) rows.push(["Altura de la defensa", RL.A.defensive_line_m, RL.B.defensive_line_m, 0, " m", 0],
    ["Largo del bloque", RL.A.block_length_m, RL.B.block_length_m, 0, " m", 0]);
  $("compare").innerHTML = rows.map(([n, a, b, d, u, better]) => {
    const m = Math.max(a || 0, b || 0) || 1;
    const wa = better && a != null && b != null && (better > 0 ? a > b : a < b);
    const wb = better && a != null && b != null && (better > 0 ? b > a : b < a);
    return `<div class="va ${wa ? "win" : ""}">${fmt(a, d)}${a != null ? u : ""}</div>
      <div class="bar l"><i style="width:${(100 * (a || 0)) / m}%;background:${A.ink}"></i></div>
      <div class="name">${n}</div>
      <div class="bar"><i style="width:${(100 * (b || 0)) / m}%;background:${B.ink}"></i></div>
      <div class="vb ${wb ? "win" : ""}">${fmt(b, d)}${b != null ? u : ""}</div>`;
  }).join("");
}

// ---------- gráficas ----------
function renderPossChart() {
  const { ctx, w, h } = fitCanvas($("possChart"));
  ctx.clearRect(0, 0, w, h);
  const d = R.data, buckets = Math.min(30, Math.max(6, Math.round(R.n / R.fps / 5)));
  const size = R.n / buckets, mid = h / 2 - 6, padL = 4;
  const bw = (w - padL * 2) / buckets;
  ctx.fillStyle = "#e3e9e6"; ctx.fillRect(padL, mid, w - padL * 2, 1);
  for (let b = 0; b < buckets; b++) {
    let pa = 0, pb = 0;
    for (let f = Math.floor(b * size); f < Math.floor((b + 1) * size); f++) {
      const i = d.possession[f]; if (i < 0) continue;
      if (d.tracks[i].team === "A") pa++; else if (d.tracks[i].team === "B") pb++;
    }
    const tot = pa + pb; if (!tot) continue;
    const x = padL + b * bw + 1.5, bwi = bw - 3, maxH = mid - 4;
    ctx.fillStyle = T("A").ink; ctx.fillRect(x, mid - (pa / tot) * maxH, bwi, (pa / tot) * maxH);
    ctx.fillStyle = T("B").ink; ctx.fillRect(x, mid + 1, bwi, (pb / tot) * maxH);
  }
  ctx.fillStyle = "#82938b"; ctx.font = "10px 'SF Mono', monospace"; ctx.textBaseline = "alphabetic";
  const secs = R.n / R.fps, stepS = [5, 10, 30, 60, 300, 600, 900].find((s) => secs / s <= 8) || 1800;
  for (let s = 0; s <= secs; s += stepS) {
    ctx.textAlign = s === 0 ? "left" : s + stepS > secs ? "right" : "center";
    ctx.fillText(mmss(s), padL + (s / secs) * (w - padL * 2), h - 1);
  }
  $("possCaption").innerHTML = `Arriba, <b style="color:${T("A").ink}">${esc(T("A").name)}</b>; abajo, <b style="color:${T("B").ink}">${esc(T("B").name)}</b>. Cada barra es un tramo de ${fmt(size / R.fps)} s.`;
}

// Metros por minuto de cada equipo por tramos (15 min en un partido; 5 min en un clip): la caída física en directo
function renderPhysChart() {
  const secs = R.n / R.fps, blockS = secs >= 2700 ? 900 : 300, nb = Math.ceil(secs / blockS);
  const cv = $("physChart"), cap = $("physCaption");
  const show = (on) => { cv.hidden = !on; cap.hidden = !on; $("physTitle").hidden = !on; };
  if (nb < 2) { show(false); return; }
  const blk = Math.round(blockS * R.fps);
  const acc = { A: Array.from({ length: nb }, () => [0, 0]), B: Array.from({ length: nb }, () => [0, 0]) };
  for (const t of R.data.tracks) {
    if (!acc[t.team] || t.role !== "player") continue;
    for (let k = 1; k < t.x.length; k++) {
      if (t.x[k] == null || t.x[k - 1] == null || t.cd[k] == null || t.cd[k - 1] == null || t.v[k] == null) continue;
      const b = Math.min(nb - 1, Math.floor((t.f0 + k) / blk));
      acc[t.team][b][0] += t.cd[k] - t.cd[k - 1]; acc[t.team][b][1] += 1;
    }
  }
  const val = (k, b) => { const [dm, fr] = acc[k][b]; return fr > R.fps * 60 ? (dm / (fr / R.fps)) * 60 : null; };
  const all = ["A", "B"].flatMap((k) => acc[k].map((_, b) => val(k, b))).filter((v) => v != null);
  if (all.length < 2) { show(false); return; }
  show(true);
  const { ctx, w, h } = fitCanvas(cv);
  ctx.clearRect(0, 0, w, h);
  const padL = 34, padR = 12, padB = 16, padT = 8;
  const lo = Math.floor((Math.min(...all) - 5) / 10) * 10, hi = Math.ceil((Math.max(...all) + 5) / 10) * 10;
  const X = (b) => padL + ((b + 0.5) / nb) * (w - padL - padR), Y = (v) => padT + (1 - (v - lo) / (hi - lo)) * (h - padT - padB);
  ctx.font = "10px 'SF Mono', monospace"; ctx.fillStyle = "#82938b"; ctx.strokeStyle = "#eef2f0"; ctx.lineWidth = 1;
  for (let v = lo; v <= hi; v += 10) {
    ctx.beginPath(); ctx.moveTo(padL, Y(v) + 0.5); ctx.lineTo(w - padR, Y(v) + 0.5); ctx.stroke();
    ctx.textAlign = "right"; ctx.textBaseline = "middle"; ctx.fillText(String(v), padL - 4, Y(v));
  }
  ctx.textAlign = "center"; ctx.textBaseline = "alphabetic";
  for (let b = 0; b < nb; b++) ctx.fillText(`${Math.round((b * blockS) / 60)}–${Math.round(Math.min(secs, (b + 1) * blockS) / 60)}'`, X(b), h - 2);
  for (const k of ["A", "B"]) {
    ctx.strokeStyle = T(k).ink; ctx.fillStyle = T(k).ink; ctx.lineWidth = 2;
    ctx.beginPath(); let open = false;
    for (let b = 0; b < nb; b++) {
      const v = val(k, b); if (v == null) { open = false; continue; }
      if (open) ctx.lineTo(X(b), Y(v)); else { ctx.moveTo(X(b), Y(v)); open = true; }
    }
    ctx.stroke();
    for (let b = 0; b < nb; b++) { const v = val(k, b); if (v != null) { ctx.beginPath(); ctx.arc(X(b), Y(v), 3, 0, Math.PI * 2); ctx.fill(); } }
  }
  cap.innerHTML = `Metros por minuto por jugador a la vista, en tramos de ${blockS / 60} min del vídeo: <b style="color:${T("A").ink}">${esc(T("A").name)}</b> y <b style="color:${T("B").ink}">${esc(T("B").name)}</b>. Una caída al final de cada parte suele ser cansancio.`;
}

function renderShapeChart() {
  const { ctx, w, h } = fitCanvas($("shapeChart"));
  ctx.clearRect(0, 0, w, h);
  const d = R.data, padL = 30, padB = 16, padT = 8, ymax = 70;
  const X = (f) => padL + (f / (R.n - 1)) * (w - padL - 90);
  const Y = (v) => padT + (1 - v / ymax) * (h - padT - padB);
  ctx.font = "10px 'SF Mono', monospace"; ctx.fillStyle = "#82938b"; ctx.strokeStyle = "#eef2f0"; ctx.lineWidth = 1;
  for (const v of [0, 20, 40, 60]) {
    ctx.beginPath(); ctx.moveTo(padL, Y(v) + 0.5); ctx.lineTo(w - 90, Y(v) + 0.5); ctx.stroke();
    ctx.textAlign = "right"; ctx.textBaseline = "middle"; ctx.fillText(`${v} m`, padL - 4, Y(v));
  }
  const win = Math.max(1, Math.round(R.n / 60));
  const series = (k, j) => {
    const out = [];
    for (let f = 0; f < R.n; f += Math.max(1, Math.floor(win / 2))) {
      let s = 0, c = 0;
      for (let g = Math.max(0, f - win); g <= Math.min(R.n - 1, f + win); g++) { const v = d.shape[g]?.[k]; if (v) { s += v[j]; c++; } }
      if (c) out.push([X(f), Y(s / c)]);
    }
    return out;
  };
  const labels = [];
  for (const k of ["A", "B"]) {
    for (const [j, dash, lbl] of [[0, [], "anchura"], [1, [5, 4], "profund."]]) {
      const pts = series(k, j); if (pts.length < 2) continue;
      ctx.strokeStyle = T(k).ink; ctx.lineWidth = 2; ctx.setLineDash(dash);
      ctx.beginPath(); pts.forEach((p, i) => (i ? ctx.lineTo(...p) : ctx.moveTo(...p))); ctx.stroke();
      labels.push({ y: pts.at(-1)[1], text: `${T(k).short} ${lbl}`, color: T(k).ink });
    }
  }
  ctx.setLineDash([]);
  labels.sort((a, b) => a.y - b.y);
  let lastY = -99;
  ctx.textAlign = "left"; ctx.textBaseline = "middle"; ctx.font = "600 10px -apple-system, sans-serif";
  for (const l of labels) { const y = Math.max(l.y, lastY + 12); ctx.fillStyle = l.color; ctx.fillText(l.text, w - 84, y); lastY = y; }
}

// Red de pases por PUESTOS (las identidades se rompen; los puestos no): posición media del puesto atacando a la derecha
function renderRoleNetwork(ctx, w, h, P, k, color) {
  const r = R.data.roles?.[k];
  const evs = (R.data.events || []).filter((e) => e.type === "pass" && e.team === k && e.fr && e.tr && e.fr !== e.tr);
  if (!r?.available || evs.length < 20) return false;
  const pos = new Map(r.roles.map((x) => [x.name, P(...x.mean_xy)]));
  const links = new Map(), touches = new Map();
  for (const e of evs) {
    if (!pos.has(e.fr) || !pos.has(e.tr)) continue;
    const key = [e.fr, e.tr].sort().join("|");
    links.set(key, (links.get(key) || 0) + 1);
    touches.set(e.fr, (touches.get(e.fr) || 0) + 1); touches.set(e.tr, (touches.get(e.tr) || 0) + 1);
  }
  const maxL = Math.max(1, ...links.values());
  for (const [key, n] of links) {
    if (n < Math.max(2, 0.12 * maxL)) continue;
    const [a, b] = key.split("|");
    ctx.strokeStyle = hexA(color, 0.25 + 0.55 * (n / maxL)); ctx.lineWidth = 1.5 + 6 * (n / maxL); ctx.lineCap = "round";
    ctx.beginPath(); ctx.moveTo(...pos.get(a)); ctx.lineTo(...pos.get(b)); ctx.stroke();
  }
  const maxT = Math.max(1, ...touches.values());
  ctx.textAlign = "center"; ctx.textBaseline = "middle";
  for (const x of r.roles) {
    const [px, py] = pos.get(x.name), rad = Math.max(9, w / 55) * (0.8 + 0.6 * ((touches.get(x.name) || 0) / maxT));
    ctx.fillStyle = color; ctx.strokeStyle = "#fff"; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(px, py, rad, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
    ctx.fillStyle = inkOn(color); ctx.font = `700 ${Math.max(8, w / 75)}px -apple-system, sans-serif`;
    ctx.fillText(roleLabel(R.team, x.name), px, py);
  }
  return true;
}

function renderNetwork() {
  const c = $("network");
  const { ctx, w, h } = fitCanvas(c);
  const k = R.team, color = T(k).ink;
  const P = drawPitch(ctx, 0, 0, w, h, { theme: "light" });
  if (renderRoleNetwork(ctx, w, h, P, k, color)) return;
  const minSecs = Math.max(3, 0.08 * R.n / R.fps);
  const ps = R.stats.players.filter((p) => p.t.team === k && p.t.role !== "referee" && p.avg && p.secs >= minSecs);
  const idx = new Set(ps.map((p) => p.i));
  const links = new Map();
  for (const e of R.data.events) {
    if (e.type !== "pass" || !idx.has(e.src) || !idx.has(e.dst)) continue;
    const key = [Math.min(e.src, e.dst), Math.max(e.src, e.dst)].join("-");
    links.set(key, (links.get(key) || 0) + 1);
  }
  const pos = new Map(ps.map((p) => [p.i, P(...p.avg)]));
  const maxL = Math.max(1, ...links.values());
  for (const [key, n] of links) {
    const [a, b] = key.split("-").map(Number);
    ctx.strokeStyle = hexA(color, 0.25 + 0.55 * (n / maxL)); ctx.lineWidth = 1.5 + 5 * (n / maxL); ctx.lineCap = "round";
    ctx.beginPath(); ctx.moveTo(...pos.get(a)); ctx.lineTo(...pos.get(b)); ctx.stroke();
  }
  const maxT = Math.max(1, ...ps.map((p) => p.touches));
  ctx.textAlign = "center"; ctx.textBaseline = "top";
  for (const p of ps) {
    const [x, y] = pos.get(p.i), r = Math.max(7, w / 70) * (0.8 + 0.6 * (p.touches / maxT));
    ctx.fillStyle = color; ctx.strokeStyle = "#fff"; ctx.lineWidth = 2;
    if (p.t.role === "goalkeeper") { ctx.beginPath(); ctx.rect(x - r, y - r, 2 * r, 2 * r); }
    else { ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2); }
    ctx.fill(); ctx.stroke();
    ctx.font = `600 ${Math.max(9, w / 60)}px -apple-system, sans-serif`;
    const label = nameOf(p.t);
    const tw = ctx.measureText(label).width;
    ctx.fillStyle = "rgba(255,255,255,.85)"; ctx.fillRect(x - tw / 2 - 3, y + r + 2, tw + 6, Math.max(9, w / 60) + 4);
    ctx.fillStyle = "#13201a"; ctx.fillText(label, x, y + r + 4);
  }
  if (!ps.length) { ctx.fillStyle = "#4b5d55"; ctx.font = "13px -apple-system"; ctx.textBaseline = "middle"; ctx.fillText("Sin datos suficientes", w / 2, h / 2); }
}

function renderHighlights() {
  const r = R.data.roles?.[R.team];
  if (r?.available) {                                    // por puestos: los tramos de un jugador se rompen, los puestos no
    const passes = {};
    for (const e of R.data.events || []) if (e.type === "pass" && e.team === R.team && e.fr) passes[e.fr] = (passes[e.fr] || 0) + 1;
    const rl = r.roles.map((x) => ({ ...x, passes: passes[x.name] || 0 }));
    const best = (key) => rl.reduce((a, x) => ((x[key] ?? -1) > (a?.[key] ?? -1) ? x : a), null);
    const who = (x) => `${x.name}${roleName(R.team, x.name) ? ` · ${roleName(R.team, x.name)}` : ""}`;
    const items = [
      ["🏃", "Más metros por minuto", best("m_per_min"), (x) => `${fmt(x.m_per_min)} m/min`],
      ["⚡", "Más rápido", best("top_speed_kmh"), (x) => `${fmt(x.top_speed_kmh, 1)} km/h`],
      ["🔥", "Más alta intensidad", best("high_intensity_m"), (x) => `${fmt(x.high_intensity_m)} m`],
      ["🎯", "Más pases dados", best("passes"), (x) => `${fmt(x.passes)}`],
    ];
    $("highlights").innerHTML = items.filter(([, , x]) => x).map(([ico, t, x, v]) => `
      <div class="hl"><div class="ico">${ico}</div><div><div class="t">${t}</div><div class="n">${esc(who(x))}</div></div><div class="v">${v(x)}</div></div>`).join("");
    return;
  }
  const ps = R.stats.players.filter((p) => p.t.team === R.team && p.t.role !== "referee");
  const best = (key) => ps.reduce((a, p) => ((p[key] ?? -1) > (a?.[key] ?? -1) ? p : a), null);
  const items = [
    ["🏃", "Más distancia", best("dist"), (p) => `${fmt(p.dist)} m`],
    ["⚡", "Más rápido", best("top"), (p) => `${fmt(p.top, 1)} km/h`],
    ["🔥", "Más alta intensidad", best("hi"), (p) => `${fmt(p.hi)} m`],
    ["🎯", "Más pases", best("passes"), (p) => `${p.passes}/${p.attempts}`],
  ];
  $("highlights").innerHTML = items.filter(([, , p]) => p).map(([ico, t, p, v]) => `
    <div class="hl"><div class="ico">${ico}</div><div><div class="t">${t}</div><div class="n">${esc(nameOf(p.t))}</div></div><div class="v">${v(p)}</div></div>`).join("");
}

const MIN_TABLE_S = 60;          // tramos más cortos: sin datos fiables (m/min de unos segundos) y sin identidad útil

function renderTable() {
  const all = R.stats.players.filter((p) => p.t.team === R.team && p.t.role !== "referee").sort((a, b) => b.dist - a.dist);
  // con nombre puesto por el entrenador se enseña siempre; si no, solo tramos de al menos un minuto
  const ps = all.filter((p) => p.secs >= MIN_TABLE_S || R.match.players?.[p.t.label]);
  const rest = all.length - ps.length, restS = all.filter((p) => !ps.includes(p)).reduce((a, p) => a + p.secs, 0);
  const hasRoles = R.data.roles?.[R.team]?.available;
  $("ptableNote").textContent = (rest ? `Solo tramos de seguimiento de al menos 1 minuto (${ps.length}); otros ${rest} tramos más cortos ` +
    `(${fmt(restS / 60, 1)} min en total) no se listan. ` : "") +
    (hasRoles ? "En retransmisión la identidad del jugador se rompe a menudo (sale de plano, cambia la cámara): los datos por puesto de arriba son la referencia." : "");
  const cols = [
    ["Jugador", null], ["Min.", (p) => fmt(p.secs / 60, 1), "secs"], ["Distancia", (p) => `${fmt(p.dist)} m`, "dist"],
    ["m/min", (p) => fmt(p.mpm), "mpm"], ["Alta int.", (p) => `${fmt(p.hi)} m`, "hi"], ["Sprints", (p) => fmt(p.sprints), "sprints"],
    ["Punta", (p) => (p.top != null ? `${fmt(p.top, 1)}` : "—"), "top"], ["Toques", (p) => fmt(p.touches), "touches"],
    ["Pases", (p) => (p.attempts ? `${p.passes}/${p.attempts}` : "—"), "passes"],
  ];
  const max = Object.fromEntries(cols.filter((c) => c[2]).map(([, , k]) => [k, Math.max(...ps.map((p) => p[k] ?? -1))]));
  $("ptable").innerHTML = `<thead><tr>${cols.map((c) => `<th>${c[0]}</th>`).join("")}</tr></thead><tbody>${ps.map((p) => `
    <tr class="${p.t.role === "goalkeeper" ? "gk" : ""}"><td>${esc(nameOf(p.t))}${R.match.players?.[p.t.label] ? `<span class="sub">${esc(p.t.label)}</span>` : ""}</td>
    ${cols.slice(1).map(([, f, k]) => `<td class="${k !== "secs" && max[k] > 0 && p[k] === max[k] ? "best" : ""}">${f(p)}</td>`).join("")}</tr>`).join("")}</tbody>`;
}

function renderEvents() {
  const d = R.data;
  $("events").innerHTML = d.events.length ? d.events.map((e) => {
    const s = d.tracks[e.src], t = d.tracks[e.dst];
    return `<div class="ev"><span class="t">${clockOr(R.data.meta, e.t)}</span><span class="k ${e.type}">${e.type === "pass" ? "pase" : "pérdida"}</span>
      <span><i style="background:${T(s.team).ink}"></i>${esc(nameOf(s))} → ${esc(nameOf(t))}</span></div>`;
  }).join("") : `<p class="caption">No se detectaron pases ni pérdidas.</p>`;
}

function renderMethod() {
  const m = R.data.meta;
  const g0 = m.calibration_gate?.valid_share, slip = m.calibration_slip?.slipping_share;
  const gate = g0 == null ? null : g0 * (m.camera_position?.kept_share ?? 1);   // líneas y posición de cámara
  $("quality").textContent = `líneas del campo reconocidas en el ${fmt(100 * m.homography_coverage)} % de los fotogramas; balón localizado en el ${fmt(100 * m.ball_detection_coverage)} % (el resto, interpolado)${m.camera_cuts.length ? `; ${m.camera_cuts.length} cambios de plano` : ""}. Las cifras marcadas «beta» están en pruebas: aún no se han comparado con GPS y su error no está medido.`
    + (gate != null ? ` La calibración pasa el control automático en el ${fmt(100 * gate)} % de los fotogramas revisados (en el resto no se cuentan datos)${m.camera_position?.fixed ? "; con cámara fija, una calibración que la sitúa en otro sitio se descarta" : ""}.` : "")
    + (slip != null ? ` Las velocidades y distancias solo cuentan donde la calibración sigue bien el movimiento de la cámara: el ${fmt(100 * (1 - slip))} % del tiempo con datos.` : "");
  $("foot").textContent = `Generado con Pizarra el ${new Date().toLocaleDateString(window.PIZARRA_LANG === "en" ? "en-GB" : "es-ES", { day: "numeric", month: "long", year: "numeric" })} · vídeo de ${mmss(m.seconds)} a ${m.width}×${m.height}${R.match.credit ? ` · ${R.match.credit}` : ""}.`;
}

function renderMoments() {
  const k = R.team, fb = R.match.feedback || {};
  const ms = (R.data.moments || []).filter((m) => m.team === k && fb[m.id] !== "ko");
  $("momTeamName").textContent = T(k).name;
  const counts = {};
  for (const m of ms) counts[m.type] = (counts[m.type] || 0) + 1;
  const entries = Object.entries(counts).sort((a, b) => (MOMENT_TYPES[a[0]].kind === "acierto") - (MOMENT_TYPES[b[0]].kind === "acierto") || b[1] - a[1]);
  $("momSummary").innerHTML = entries.length ? entries.map(([t, c]) =>
    `<div class="mom-sum ${MOMENT_TYPES[t].kind === "acierto" ? "ok" : ""}"><div class="n">${c}</div><div class="l">${MOMENT_TYPES[t].title}</div></div>`).join("")
    : `<p class="caption">No se detectaron momentos para este equipo en los tramos en que se le ve casi entero.</p>`;
  const top = ms.slice().sort((a, b) => (b.kind === "fallo") - (a.kind === "fallo") || b.score - a.score).slice(0, 10).sort((a, b) => a.start - b.start);
  $("momReport").innerHTML = top.map((m) => `<div class="mom-row"><span class="t">${clockOr(R.data.meta, m.t)}</span>
    <span class="ty ${m.kind}">${MOMENT_TYPES[m.type].title}</span>
    <span class="tx">${momentText(m, nameOfLabel)}${fb[m.id] === "ok" ? '<span class="chk" title="Validado por el entrenador">Validado</span>' : ""}</span></div>`).join("");
}
const nameOfLabel = (l) => {
  const t = (R._lab ??= new Map(R.data.tracks.map((x) => [x.label, x]))).get(l);
  return R.match?.players?.[l] || t?.pname || l;
};

const ROLE_ABBR = { "Lateral izquierdo": "LI", "Lateral derecho": "LD", "Central": "DFC", "Central izquierdo": "DFCI",
  "Central derecho": "DFCD", "Carrilero izquierdo": "CRI", "Carrilero derecho": "CRD", "Pivote izquierdo": "PIVI",
  "Pivote derecho": "PIVD", "Mediocentro defensivo": "MCD", "Mediocentro": "MC", "Mediocentro izquierdo": "MCI",
  "Mediocentro derecho": "MCDE", "Interior izquierdo": "INI", "Interior derecho": "IND", "Medio izquierdo": "MI",
  "Medio derecho": "MD", "Mediapunta": "MP", "Mediapunta izquierdo": "MPI", "Mediapunta derecho": "MPD",
  "Extremo izquierdo": "EI", "Extremo derecho": "ED", "Delantero centro": "DC", "Delantero izquierdo": "DCI",
  "Delantero derecho": "DCD" };

function renderRoles() {
  const r = R.data.roles?.[R.team];
  $("rolesSheet").hidden = !r?.available;
  if (!r?.available) return;
  $("rolesTeam").textContent = T(R.team).name;
  $("rolesForm").innerHTML = `<b>${esc(r.formation)}</b>${r.formation_alt ? ` <span class="sub">(o ${esc(r.formation_alt)})</span>` : ""} <span class="sub">con balón ${esc(r.formation_in_possession || "—")} · sin balón ${esc(r.formation_out_of_possession || "—")}</span>` +
    (r.lineup_names ? `<div class="sub">${r.lineup_source === "ESPN"
      ? "Nombres de la alineación oficial (ESPN) emparejados por puesto: orientativos (en el vídeo, los confirmados por dorsal van sin «?»)"
      : "Nombres según la alineación que enseñó la retransmisión (por posición en su dibujo)"}${r.lineup_gk ? ` · portero ${esc(r.lineup_gk)}` : ""}.</div>` : "");
  $("rolesSub").textContent = `Defensa a ${fmt(r.defensive_line_m)} m de su portería · bloque de ${fmt(r.block_length_m)} m de largo y ${fmt(r.block_width_m)} m de ancho (medianas).`;
  const rows = [...r.roles].sort((a, b) => b.rel[0] - a.rel[0] || b.rel[1] - a.rel[1]);
  $("rolesTable").innerHTML = `<thead><tr><th>Puesto</th><th>Min.</th><th>Distancia</th><th>m/min</th><th>Con · sin balón</th><th title="Pases completados · de ellos, progresivos">Pases · prog.</th><th>Alta int.</th><th>Sprints</th><th>Punta</th></tr></thead><tbody>${rows.map((x) => `
    <tr><td>${esc(x.name)}<span class="sub">${ROLE_ABBR[x.name] || ""}</span>${roleName(R.team, x.name) ? `<br><b>${esc(roleName(R.team, x.name))}</b>` : ""}</td><td>${fmt(x.minutes)}</td><td>${fmt(x.distance_m)} m</td>
    <td>${fmt(x.m_per_min)}</td><td>${fmt(x.m_per_min_in)} · ${fmt(x.m_per_min_out)}</td><td>${(() => { const p = R.data.passing?.[R.team]?.by_role?.[x.name]; return p ? `${fmt(p.passes)} · ${fmt(p.progressive)}` : "—"; })()}</td><td>${fmt(x.high_intensity_m)} m</td><td>${fmt(x.sprints)}</td><td>${x.top_speed_kmh != null ? fmt(x.top_speed_kmh, 1) : "—"}</td></tr>`).join("")}</tbody>`;
  const cv = $("rolesPitch"), wpx = cv.clientWidth || 520;
  cv.width = wpx * 2; cv.height = Math.round(wpx * 2 * PITCH.W / PITCH.L);
  const ctx = cv.getContext("2d"), W = cv.width, H = cv.height;
  ctx.clearRect(0, 0, W, H);
  drawPitch(ctx, 0, 0, W, H, { theme: "light" });
  const sx = W / PITCH.L, sy = H / PITCH.W, col = T(R.team).color;
  ctx.font = `600 ${Math.round(W / 45)}px system-ui, sans-serif`; ctx.textAlign = "center";
  for (const x of r.roles) {
    const px = (PITCH.L / 2 + x.rel[0] * 1.6) * sx, py = (PITCH.W / 2 - x.rel[1]) * sy, ab = roleLabel(R.team, x.name);
    const rad = Math.max(W / 40, ctx.measureText(ab).width / 2 + 8);
    ctx.fillStyle = col; ctx.beginPath(); ctx.arc(px, py, rad, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = "rgba(0,0,0,.6)"; ctx.lineWidth = 2; ctx.stroke();
    ctx.fillStyle = inkOn(col); ctx.fillText(ab, px, py + W / 130);
  }
}

function renderTeamPart() {
  const k = R.team;
  renderMoments();
  $("netTeam").textContent = T(k).name; $("tableTeam").textContent = T(k).name;
  document.querySelectorAll("#teamSeg .seg-btn").forEach((b) => b.classList.toggle("active", b.dataset.team === k));
  renderKpis(); renderNetwork(); renderHighlights(); renderRoles(); renderTable();
}

function renderAll() {
  renderHead(); renderCompare(); renderPossChart(); renderPhysChart(); renderShapeChart(); renderEvents(); renderMethod(); renderTeamPart();
}

(async function init() {
  if (!R.id) { location.href = "index.html"; return; }
  try { R.match = await api(`/api/matches/${encodeURIComponent(R.id)}`); }
  catch { document.querySelector(".report").innerHTML = `<section class="sheet">No se encontró el partido. <a href="index.html">Volver</a></section>`; return; }
  const A = T("A"), B = T("B");
  renderTopbar("report", [{ text: "Partidos", href: "index.html" }, { text: `${A.name} – ${B.name}` }]);
  $("navExtra").innerHTML = `<a href="partido.html?id=${encodeURIComponent(R.id)}">Análisis</a><a href="calibrar.html?id=${encodeURIComponent(R.id)}">Calibrar</a><a class="active" href="informe.html?id=${encodeURIComponent(R.id)}">Informe</a>`;
  document.title = `Informe · ${A.name} – ${B.name}`;
  R.team = ["A", "B"].includes(qs("team")) ? qs("team") : R.match.our || "A";
  $("teamSeg").innerHTML = ["A", "B"].map((k) => `<button class="seg-btn" data-team="${k}"><i style="background:${T(k).color}"></i>${esc(T(k).name)}${R.match.our === k ? " (tu equipo)" : ""}</button>`).join("");
  $("teamSeg").onclick = (e) => { const b = e.target.closest("[data-team]"); if (b) { R.team = b.dataset.team; renderTeamPart(); } };
  // PDF generado en el servidor (no depende del diálogo de impresión, que no aparece en todos los navegadores);
  // si el servidor no puede (sin Chrome instalado), se abre el diálogo de impresión del navegador
  $("pdfBtn").onclick = async () => {
    const btn = $("pdfBtn"), label = btn.lastChild.textContent;
    btn.disabled = true; btn.lastChild.textContent = " Preparando PDF…";
    toast("Preparando el PDF del informe (unos segundos)…", 4000);
    const fname = `Informe ${T("A").name} - ${T("B").name}${R.team !== (R.match.our || "A") ? ` (${T(R.team).name})` : ""}.pdf`;
    if (window.pywebview?.api?.save_pdf) {               // app de escritorio: se guarda en Descargas y se enseña en el Finder
      try {
        const r = await window.pywebview.api.save_pdf(R.id, R.team, fname);
        toast(r.ok ? "PDF guardado en Descargas" : `No se pudo generar el PDF: ${r.error}`, 5000);
      } finally { btn.disabled = false; btn.lastChild.textContent = label; }
      return;
    }
    try {
      const r = await fetch(`/api/matches/${encodeURIComponent(R.id)}/report.pdf?team=${R.team}`);
      if (!r.ok) throw new Error(await r.text());
      const url = URL.createObjectURL(await r.blob());
      const a = document.createElement("a");
      a.href = url; a.download = fname;
      document.body.appendChild(a); a.click(); a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 60000);
      toast("PDF descargado");
    } catch (e) {
      toast("No se pudo generar el PDF en el servidor; se abre la impresión del navegador", 4000);
      window.print();
    } finally {
      btn.disabled = false; btn.lastChild.textContent = label;
    }
  };
  $("copyLink").onclick = async () => { try { await navigator.clipboard.writeText(location.href); toast("Enlace copiado"); } catch { toast(location.href, 4000); } };
  R.data = expandTracks(await api(`data/${encodeURIComponent(R.id)}.json`));
  R.fps = R.data.meta.fps; R.n = R.data.meta.frames;
  setPitchProfile(R.data.meta.profile);
  R.stats = computeStats();
  // fiabilidad: cifras por jugador y pases en pruebas; las de equipo, solo si el campo se ve en poco vídeo
  for (const h of document.querySelectorAll("main h2, main h3")) {
    const t = h.textContent.trim();
    const kind = /^(Rendimiento físico|Intensidad|Posiciones medias|Cronología de pases)/.test(t) ? "player"
      : /^(Comparativa de equipos|Posesión|Forma del equipo|Dibujo)/.test(t) ? "team" : null;
    if (kind && !h.querySelector(".beta-tag")) h.insertAdjacentHTML("beforeend", betaTag(kind, R.data.meta));
  }
  renderAll();
  let t; new ResizeObserver(() => { clearTimeout(t); t = setTimeout(renderAll, 100); }).observe(document.body);
  window.addEventListener("beforeprint", renderAll);
})();
