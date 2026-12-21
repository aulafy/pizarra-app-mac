"use strict";

// Una lectura temporal no autoriza a atribuir toda la pista a una persona.
function nombreGlobal(t) {
  if (!t?.pname) return null;
  const dorsal=["dorsal","dorsal-enlace"].includes(t.pname_src) || /^#\d+$/.test(t.pname);
  if (!t.pseg?.length) return dorsal ? null : t.pname;
  let next=0, supported=false;
  for (const [a,b,name,sure] of t.pseg) {
    if (name!==t.pname || a!==next || b<a) return null;
    next=b+1;
    supported ||= !!sure;
  }
  if (next!==(t.n ?? t.x?.length) || (dorsal && !supported)) return null;
  return t.pname;
}

function pistaEnRevision(t,manual) {
  return !!(t?.pname && !manual?.[t.label] && !nombreGlobal(t));
}

// Leer antes de fillBoxGaps. IDs de seguimiento y personas no son equivalentes.
function identidadTemporal(t, f) {
  if (!t.pseg) return [t.pname || null,false];
  const k = f-t.f0;
  const seg = t.pseg.find(([a,b])=>a<=k && k<=b);
  return seg ? [seg[2],!!seg[3]] : [null,false];
}

function identidadesSegundo(r, d, manual) {
  const names = new Set(), numbers = new Set();
  for (const [id,labels] of r.ids) {
    const t = d.tracks[id];
    const assigned = manual?.[t.label];
    for (const text of assigned ? [assigned] : labels) {
      const bucket = /^#?\s*\d+$/.test(text.trim()) ? numbers : names;
      bucket.add(t.team+"|"+text);
    }
  }
  return [names.size,numbers.size];
}

function coberturaSegundos(d) {
  const {fps, frames} = d.meta;
  const rows = [];
  for (let f=0; f<frames; f++) {
    const sec = Math.floor(f/fps);
    const r = rows[sec] ??= {sec, first:f, frames:0, ball:0, projected:0, possession:0,
      positions:0, passes:0, ids:new Map()};
    r.frames++;
    const b = d.ball[f];
    if (b?.[4]) {
      r.ball++;
      if (Number.isFinite(b[2]) && Number.isFinite(b[3])) r.projected++;
    }
    if (d.possession[f] >= 0 && d.possession[f] != null) r.possession++;
    let placed = 0;
    for (const [id] of d.boxes[f] || []) {
      const t = d.tracks[id];
      if (!t || !["player","goalkeeper"].includes(t.role)) continue;
      const k = f-t.f0;
      if (!Number.isFinite(t.x[k]) || !Number.isFinite(t.y[k])) continue;
      if (t.est?.some(([a,b]) => a<=k && k<=b)) continue;
      if (!r.ids.has(id)) r.ids.set(id,new Set());
      const [text] = identidadTemporal(t,f);
      if (text) r.ids.get(id).add(text);
      placed++;
    }
    r.positions = Math.max(r.positions,placed);
  }
  for (const e of d.events) {
    const r = rows[Math.floor(e.frame/fps)];
    if (r && e.type === "pass") r.passes++;
  }
  return rows;
}

function tramosSinBalon(rows) {
  const runs = [];
  for (const r of rows) {
    if (r.ball) continue;
    const prev = runs[runs.length-1];
    if (prev && prev.end+1 === r.sec) {
      prev.end = r.sec;
      prev.frames += r.frames;
    } else {
      runs.push({start:r.sec,end:r.sec,frames:r.frames});
    }
  }
  return runs;
}

function montarCobertura(state, video, seek, clock) {
  const rows = coberturaSegundos(state.data);
  const el = id => document.getElementById(id);
  const range = el("qualityRange");
  range.max = rows.length-1;
  const gaps = rows.filter(r=>!r.ball);
  const runs = tramosSinBalon(rows);
  el("qualityTitle").textContent = `Cobertura por segundo · ${gaps.length} de ${rows.length} sin detectar balón`;
  const canvas = el("qualityMap");
  canvas.width = rows.length;
  const ctx = canvas.getContext("2d");
  rows.forEach(r=>{
    ctx.fillStyle = r.projected ? "#63d7a4" : r.ball ? "#e4ae58" : "#596269";
    ctx.fillRect(r.sec,0,1,canvas.height);
  });
  const jump = sec => { video.pause(); seek(rows[sec].first); };
  range.oninput = () => jump(+range.value);
  const prev = el("qualityPrev"), next = el("qualityNext"), longest = el("qualityLongest");
  const biggest = runs.reduce((a,b)=>!a || b.frames>a.frames ? b : a,null);
  for (const btn of [prev,next,longest]) btn.disabled = !runs.length;
  if (biggest) {
    longest.textContent = `Más largo · ${fmt(biggest.frames/state.data.meta.fps,1)} s`;
    longest.onclick = () => jump(biggest.start);
    prev.onclick = () => {
      const sec = Math.floor(state.frame/state.fps);
      const earlier = runs.filter(r=>r.end<sec);
      jump((earlier[earlier.length-1] || runs[runs.length-1]).start);
    };
    next.onclick = () => {
      const sec = Math.floor(state.frame/state.fps);
      jump((runs.find(r=>r.start>sec) || runs[0]).start);
    };
  }
  canvas.style.cursor = "pointer";
  canvas.onclick = e => {
    const rect = canvas.getBoundingClientRect();
    jump(Math.min(rows.length-1,Math.max(0,Math.floor((e.clientX-rect.left)*rows.length/rect.width))));
  };
  let last = -1;
  return (force) => {
    const sec = Math.floor(state.frame/state.fps);
    if (!force && sec===last) return;
    const r = rows[sec];
    if (!r) return;
    last = sec;
    range.value = sec;
    const gap = runs.findIndex(g=>g.start<=sec && sec<=g.end);
    el("qualityGap").textContent = gap<0 ? "" : `Tramo ${gap+1} de ${runs.length} sin detectar el balón · ${clock(runs[gap].start)} · ${fmt(runs[gap].frames/state.fps,1)} s`;
    const [names,numbers] = identidadesSegundo(r,state.data,state.match.players);
    el("qualityText").textContent = `${clock(sec)} · Balón detectado en ${r.ball} de ${r.frames} fotogramas, situado en campo en ${r.projected}. Posesión asignada en ${r.possession}. `+
      `Máximo simultáneo de jugadores situados con detección: ${r.positions}. Nombres asociados: ${names}. Dorsales sin nombre: ${numbers}. Pases propuestos: ${r.passes}.`;
  };
}
