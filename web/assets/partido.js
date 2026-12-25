"use strict";
/* Análisis interactivo de un partido. Requiere common.js. */

const LAST_WINDOW_S = 300;

const state = {
  id: qs("id"), match: null, data: null, fps: 25, n: 0, frame: 0, selected: null, scope: "full", filter: "all",
  toggles: { stable: true, labels: true, ball: true, shape: true, trail: true, lines: false, space: false },
  sort: { key: "distance", dir: -1 }, lastDrawn: -1,
  mom: { team: "all", kind: "all", type: null, active: null },
};

const video = $("video");
const overlay = $("overlay");
const minimap = $("minimap");
$("povLink").addEventListener("click", (event) => {
  event.preventDefault();
  const params = new URLSearchParams({ id: state.id, t: String(video.currentTime || 0) });
  if (state.selected != null) params.set("player", String(state.selected));
  location.href = `primera-persona.html?${params}`;
});

$("movLink").addEventListener("click", (event) => {
  // análisis del movimiento (experimental): el instante actual y, si hay jugador seleccionado, su recuadro
  event.preventDefault();
  const params = new URLSearchParams({ id: state.id, t: (video.currentTime || 0).toFixed(2) });
  const b = state.selected != null && (state.data.boxes[state.frame] || []).find((x) => x[0] === state.selected);
  if (b) params.set("box", b.slice(1, 5).map((v) => Math.round(v)).join(","));
  location.href = `movimiento.html?${params}`;
});

// ---------- identidad de equipos y jugadores ----------
// Círculo bajo los pies con un halo que contrasta con el césped: una equipación oscura (negro, granate, rayas que
// salen grises) no se veía sobre la hierba. Halo blanco bajo colores oscuros y oscuro bajo los claros.
function footRing(ctx, cx, fy, rw, c, lw) {
  const n = parseInt(String(c).slice(1), 16);
  const lum = c.startsWith("#") ? _lum([(n >> 16) & 255, (n >> 8) & 255, n & 255]) : 0.5;
  ctx.beginPath(); ctx.ellipse(cx, fy, rw, rw * 0.32, 0, -0.25 * Math.PI, 1.25 * Math.PI);
  ctx.strokeStyle = lum < 0.25 ? "rgba(255,255,255,.85)" : "rgba(0,0,0,.5)"; ctx.lineWidth = lw + 2.5; ctx.stroke();
  ctx.strokeStyle = c; ctx.lineWidth = lw; ctx.stroke();
}
function colorOf(t) {
  if (!t) return "#9ca3af";
  if (t.role === "referee") return REF_COLOR;
  return t.team ? teamInfo(state.match, t.team).ui : "#9ca3af";
}
// nombre: el que puso el entrenador, si no el de la alineación oficial por su puesto (t.pname), si no la etiqueta
const nameOf = (t) => (t ? state.match?.players?.[t.label] || nombreGlobal(t) || t.label : "?");
// en el vídeo, el nombre de ese momento (un track puede cambiar de nombre si dos se disputaban el mismo puesto)
// [nombre, seguro]: seguro = puesto por el entrenador o confirmado por el dorsal; si no, probable (por su puesto)
function nameAt(t, f) {
  if (!t) return [null, false];
  if (state.match?.players?.[t.label]) return [state.match.players[t.label], true];
  const temporal=identidadTemporal(t,f);
  if(temporal[1]) return temporal;
  const link=t.visualLink;
  if(link && !temporal[0] && f>=link.start && f<=link.end){
    const original=state.data.tracks[link.parent];
    if(original && !state.match?.players?.[original.label]) return [original.label,false];
  }
  const id=state.liveIndex?.get(t);
  if(state.continuity?.risk.get(f)?.has(id)) return [t.label,false];
  const parent=state.continuity?.alias.get(id);
  if(parent!=null && !temporal[0]) return [state.data.tracks[parent].label,false];
  return temporal;
}
// recuadros sin posición en el campo con dorsal leído
function ghostName(id, f) {
  const segs = state.data.official?.ghost_names?.[String(id)];
  if (!segs) return null;
  for (const [a, b, nm] of segs) if (f >= a - 12 && f <= b + 12) return nm;
  return null;
}
const teamName = (k) => teamInfo(state.match, k).name;
const teamColor = (k) => teamInfo(state.match, k).color;

// plantilla: { A: [{num, name}], B: [...] }. Admite listas pegadas del acta: "9 Javi", "9. Javi", "Javi (9)", "Javi 9"
const ROSTER_SKIP = /^(titulares|suplentes|banquillo|convocados|convocatoria|entrenador|delegado|cuerpo t[ée]cnico|dorsal|jugadores?)\b/i;
function parseRoster(text) {
  const out = [], seen = new Set();
  for (const raw of (text || "").split(/\r?\n/)) {
    const line = raw.replace(/\s+/g, " ").trim();
    if (!line || ROSTER_SKIP.test(line)) continue;
    let m = line.match(/^#?(\d{1,2})\s*[.\-·:)|]?\s+(.+)$/) || line.match(/^(.+?)\s*[(\[#-]?\s*(\d{1,2})\s*[)\]]?$/);
    let num = null, name = line;
    if (m) [num, name] = /^\d/.test(m[1]) ? [m[1], m[2]] : [m[2], m[1]];
    name = name.replace(/\s*\((c|cap\.?|capit[áa]n|por|gk)\)\s*$/i, "").trim();
    if (!name || name.length > 40) continue;
    const key = `${num}|${name.toLowerCase()}`;
    if (seen.has(key)) continue;
    seen.add(key); out.push({ num: num ? +num : null, name });
  }
  return out;
}
const rosterLabel = (e) => (e.num != null ? `${e.num} · ${e.name}` : e.name);
const rosterText = (list) => (list || []).map((e) => (e.num != null ? `${e.num} ${e.name}` : e.name)).join("\n");
function drawRosterInfo() {
  const r = state.match?.roster || {};
  const nA = r.A?.length || 0, nB = r.B?.length || 0;
  const named = Object.keys(state.match?.players || {}).length;
  $("rosterInfo").textContent = nA || nB
    ? `Plantilla: ${teamName("A")} ${nA} · ${teamName("B")} ${nB} jugadores · ${named} con nombre en este partido. Selecciona un jugador y pulsa «Nombre».`
    : "Sin plantilla: pega la lista de cada equipo para poner nombres en un clic.";
}

function applyTeams() {
  const A = teamInfo(state.match, "A"), B = teamInfo(state.match, "B");
  document.documentElement.style.setProperty("--a", A.ui);
  document.documentElement.style.setProperty("--b", B.ui);
  document.querySelectorAll(".tname-a").forEach((e) => (e.textContent = A.name));
  document.querySelectorAll(".tname-b").forEach((e) => (e.textContent = B.name));
  document.querySelectorAll(".tshort-a").forEach((e) => (e.textContent = A.short));
  document.querySelectorAll(".tshort-b").forEach((e) => (e.textContent = B.short));
  document.querySelectorAll(".team-badge.a b").forEach((e) => (e.style.color = inkOn(A.ui)));
  document.querySelectorAll(".team-badge.b b").forEach((e) => (e.style.color = inkOn(B.ui)));
  $("possA").style.color = inkOn(A.ui); $("possB").style.color = inkOn(B.ui);
  const team = (t) => `<span class="crest" style="background:${t.color};color:${inkOn(t.color)}">${esc(t.short)}</span>
    <div style="min-width:0"><div class="tn">${esc(t.name)}</div>${state.match.our === t.key ? '<span class="tag-our">TU EQUIPO</span>' : ""}</div>`;
  $("mhA").innerHTML = team(A); $("mhB").innerHTML = team(B);
  const m = state.match;
  $("mhMeta").textContent = [m.competition, m.matchday ? `Jornada ${m.matchday}` : null, m.date ? fmtDate(m.date) : null, m.venue, m.credit]
    .filter(Boolean).join(" · ") || (m.demo ? "Clip de demostración" : "");
  document.title = `Pizarra · ${A.name} – ${B.name}`;
}

// ---------- acceso a datos ----------
const trackAt = (t, f) => { const k = f - t.f0; return k >= 0 && k < t.x.length ? k : -1; };
const isEst = (t, f) => { const k = f - t.f0; return !!t.est && t.est.some(([a, b]) => k >= a && k <= b); };
const posAt = (t, f) => { const k = trackAt(t, f); return k < 0 || t.x[k] == null ? null : [t.x[k], t.y[k]]; };
const clampK = (t, f) => Math.min(Math.max(f - t.f0, -1), t.x.length - 1);

function playerStats(t, fa, fb) {
  const kb = clampK(t, fb), ka = clampK(t, fa - 1);
  if (kb < 0) return null;
  const cd = (k) => (k < 0 ? 0 : t.cd[k] ?? 0), hi = (k) => (k < 0 ? 0 : t.hi[k] ?? 0);
  const k0 = Math.max(0, ka + 1);
  let top = null, vis = 0, run = 0;
  for (let k = k0; k <= kb; k++) {
    if (t.v1[k] != null && (top == null || t.v1[k] > top)) top = t.v1[k];
    if (t.x[k] != null) vis++;
    if (t.v[k] != null) run++;                      // velocidad fiable (calibración que no resbala)
  }
  for (const [a, b] of t.est || []) {
    vis -= Math.max(0, Math.min(b, kb) - Math.max(a, k0) + 1);
  }
  // secs: tiempo a la vista; vsecs: tiempo con velocidad fiable, la base de m/min y de las cifras por 90'
  const secs = vis / state.fps, vsecs = run / state.fps, dist = cd(kb) - cd(ka);
  const ti = state.data.tracks.indexOf(t);
  const ev = state.data.events.filter((e) => e.frame >= fa && e.frame <= fb && e.src === ti);
  let touches = 0;
  const poss = state.data.possession;
  for (let f = Math.max(fa, 0); f <= fb; f++) if (poss[f] === ti && poss[f - 1] !== ti) touches++;
  return { dist, hiDist: hi(kb) - hi(ka), top, secs, vsecs, mpm: vsecs >= MIN_PLAYER_SPEED_S ? (dist / vsecs) * 60 : null,
    sprints: t.sprints.filter((f) => f >= fa && f <= fb).length,
    passes: ev.filter((e) => e.type === "pass").length, attempts: ev.length, touches,
    now: trackAt(t, fb) >= 0 ? t.v[fb - t.f0] : null };
}

function windowFrames() {
  const fb = state.scope === "full" ? Math.max(0, state.n - 1) : state.frame;
  return [state.scope === "last" ? Math.max(0, fb - Math.round(LAST_WINDOW_S * state.fps) + 1) : 0, fb];
}

// ---------- overlay del vídeo ----------
function roundRect(ctx, x, y, w, h, r) {
  ctx.beginPath(); ctx.moveTo(x + r, y); ctx.arcTo(x + w, y, x + w, y + h, r); ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r); ctx.arcTo(x, y, x + w, y, r); ctx.closePath();
}

function visualKit(t,f) {
  if (!state.toggles.stable) return t.team;
  if (t.kitSegments) return t.kitSegments.find(([a,b])=>a<=f && f<=b)?.[2] || "?";
  return teamsDoubtful(state.data.meta, state.match) ? "?" : t.team;
}
function showIdentity(t,f) {
  if(!state.toggles.stable) return true;
  if(state.match?.players?.[t.label]) return true;
  return visualKit(t,f)===t.team && !state.continuity.risk.get(f)?.has(state.liveIndex.get(t)) && nameAt(t,f)[1];
}
// El informe del laboratorio nunca se mezcla con state.data ni con las estadísticas.
let calibrationPreview = null;

function reviewDecoder() {
  const source=document.createElement("video");
  source.muted=true;
  source.playsInline=true;
  source.preload="auto";
  const waitFor=(event,action)=>new Promise((resolve,reject)=>{
    const cleanup=()=>{
      clearTimeout(timer);
      source.removeEventListener(event,ok);
      source.removeEventListener("error",fail);
    };
    const ok=()=>{ cleanup(); resolve(); };
    const fail=()=>{ cleanup(); reject(new Error(event)); };
    const timer=setTimeout(fail,15000);
    source.addEventListener(event,ok);
    source.addEventListener("error",fail);
    try { action(); } catch { fail(); }
  });
  return {source,waitFor};
}

async function compararEquipacion(first,second) {
  const {source,waitFor}=reviewDecoder();
  const canvas=document.createElement("canvas");
  canvas.width=8; canvas.height=12;
  const ctx=canvas.getContext("2d",{willReadFrequently:true});
  ctx.imageSmoothingQuality="high";
  async function sample({focus,box:[x,y,u,v]}) {
    if (u-x<8 || v-y<24 || x<0 || y<0 || u>source.videoWidth || v>source.videoHeight) return null;
    const time=(focus+.5)/state.fps;
    await waitFor("seeked",()=>{source.currentTime=time;});
    if (Math.abs(source.currentTime-time)>1/state.fps || source.readyState<2) throw Error();
    ctx.drawImage(source,x,y,u-x,v-y,0,0,8,12);
    return ctx.getImageData(0,0,8,12).data.filter((_,i)=>i%4!==3);
  }
  try {
    await waitFor("loadedmetadata",()=>{source.src=video.currentSrc || video.src;});
    if (source.videoWidth!==state.data.meta.width || source.videoHeight!==state.data.meta.height) throw Error();
    return coincideEquipacion(await sample(first),await sample(second));
  } finally {source.removeAttribute("src"); source.load();}
}

function reviewedSummary(label,clips) {
  const stats=Coach.reviewedStats(state.data,clips,label);
  if (!stats) return "";

  const values=[
    [t("Tiempo revisado"),fmt(stats.duration,1)+" s"],
    [t("Tiempo medido"),fmt(stats.measured,1)+" s"],
    [t("Distancia parcial"),stats.distance===null?"—":fmt(stats.distance,1)+" m"],
    [t("Pases con salida conocida"),stats.passes??"—"],
    [t("Recepciones"),stats.received]
  ];
  const coverage=stats.coverage;
  return `<div class="reviewMetrics">${values.map(([k,v])=>`<div><small>${k}</small><strong>${v}</strong></div>`).join("")}</div>
    <small>${t("La distancia solo cubre el tiempo medido. Pases y recepciones estimados en tramos aceptados. La raya indica datos insuficientes.")}</small>
    <small>${t("Tiempo sin posición")}: ${fmt(coverage.missing,1)} s · ${t("Posición estimada")}: ${fmt(coverage.estimated,1)} s · ${t("Sin velocidad válida")}: ${fmt(coverage.speed,1)} s</small>`;
}

async function exportPlayerReview(label, clips) {
  const summary=reviewedSummary(label,clips);
  const en=window.PIZARRA_LANG==="en";
  const {source,waitFor}=reviewDecoder(), canvas=document.createElement("canvas");
  const ctx=canvas.getContext("2d");
  canvas.width=960; canvas.height=540;
  const title=esc(state.match.title || state.id);
  const playerTitle=label.includes("#") ? esc(teamName(label[0]))+" · "+esc(label) : esc(label);
  const pages=[];
  try {
    await waitFor("loadedmetadata",()=>{ source.src=video.currentSrc || video.src; });
    const w=source.videoWidth,h=source.videoHeight;
    if (w!==state.data.meta.width || h!==state.data.meta.height) throw Error();
    for (const r of clips) {
      const time=(r.focus+.5)/state.fps;
      await waitFor("seeked",()=>{source.currentTime=time;});
      if (Math.abs(source.currentTime-time)>1/state.fps || source.readyState<2) throw Error();
      const [x,y,u,v]=r.box;
      const cw=Math.min(w,h*16/9,Math.max(w*.36,(v-y)*7));
      const ch=cw*9/16;
      const left=Math.max(0,Math.min(w-cw,(x+u-cw)/2));
      const top=Math.max(0,Math.min(h-ch,(y+v-ch)/2));
      ctx.drawImage(source,left,top,cw,ch,0,0,960,540);
      const scale=960/cw;
      for (const [color,width] of [["#10201d",8],["#5bffcf",4]]) {
        ctx.lineWidth=width; ctx.strokeStyle=color;
        ctx.strokeRect((x-left)*scale-4,(y-top)*scale-4,(u-x)*scale+8,(v-y)*scale+8);
      }
      const note=r.note.trim();
      pages.push(`<article><img alt="${esc(label)} · ${mmss(r.focus/state.fps)}" src="${canvas.toDataURL("image/jpeg",.88)}">
        <section><strong>${r.start===r.end?mmss(r.focus/state.fps):mmss(r.start/state.fps)+" – "+mmss(r.end/state.fps)}</strong>
        <small>${en?"Still":"Fotograma"} · ${mmss(r.focus/state.fps)}</small>
        ${note?`<p>${esc(note)}</p>`:""}</section></article>`);
    }
  } finally { source.removeAttribute("src"); source.load(); }
  const body=`<!doctype html><html lang="${en?"en":"es"}"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'">
    <title>Pizarra · ${esc(label)} · ${title}</title><style>
    *{box-sizing:border-box}body{font:16px/1.45 system-ui;color:#122937;background:#eff4f5;max-width:980px;margin:auto;padding:3%;overflow-wrap:anywhere}
    header{border-top:5px solid #08795d;padding:18px 0}b{color:#08795d;letter-spacing:2px;font-size:13px}
    .reviewMetrics{display:flex;flex-wrap:wrap;gap:12px 24px;margin:6px 0}
    .reviewMetrics strong{color:#08795d}header>small{font-size:12px}
    h1{margin:.25em 0;font-size:32px;line-height:1.2}
    article{display:grid;grid-template-columns:55% 1fr;align-items:center;background:white;border:1px solid #cddade;border-radius:12px;overflow:hidden;margin:0 0 16px;break-inside:avoid}
    img{width:100%;display:block}section{padding:18px}strong{font-size:20px}small{display:block;color:#465f69}p{white-space:pre-wrap;margin:12px 0 0}
    @media screen and (max-width:660px){article{display:block}}@media print{body{padding:0;background:white;font-size:11pt}header{break-after:avoid}}
    </style><header><b>PIZARRA · ${t("FICHA INDIVIDUAL")}</b><h1>${playerTitle}</h1>${title}${summary}</header>
    ${pages.join("")}<small>${t("Selección de tramos revisados. Los tiempos corresponden al vídeo original.")}</small></html>`;
  downloadText("pizarra_"+label.replace("#","-")+"_"+Date.now()+".html","text/html",body);
}

function setupIdentityReview() {
  const panel=$("idReview"), picker=$("idFile"), list=$("idCases"), status=$("idStatus");
  const key="pizarra.identity."+state.id;
  const format="pizarra-identity-v1";
  $("idExport").onclick=()=>{
    if (!rows.length) return;
    const report={format,video:state.data.meta.video,frames:state.n,fps:state.fps,aliases:rows};
    downloadText("pizarra_identidades_"+state.id+"_"+Date.now()+".json","application/json",JSON.stringify(report));
  };
  let rows=[], saved=true;
  const labels=["Pendiente","Aceptada","Original"];
  const refresh=()=>{
    $("idControls").hidden=!rows.length;
    const pending=rows.filter(r=>!r.decision).length;
    const index=Math.max(0,list.selectedIndex);
    list.replaceChildren(...rows.map((r,i)=>new Option(
      (r.start===r.end?mmss(r.focus/state.fps):mmss(r.start/state.fps)+" – "+mmss(r.end/state.fps))+"   "+(r.track===null?t("Recuadro manual"):r.original)+" → "+r.display+" · "+t(labels[r.decision]),i)));
    if (rows.length) list.selectedIndex=index;
    $("idNote").value=rows[index]?.note || "";
    const groups=new Map();
    rows.forEach((r,i)=>{
      if (r.decision!==1) return;
      if (!groups.has(r.display)) groups.set(r.display,[]);
      groups.get(r.display).push(i);
    });
    $("idClips").hidden=!groups.size;
    $("idGroups").replaceChildren();
    for (const [label,indices] of groups) {
      const group=document.createElement("div"), name=document.createElement("strong");
      group.className="idRow";
      name.textContent=label.includes("#")?teamName(label[0])+" · "+label:label;
      group.append(name);
      for (const i of indices) {
        const btn=document.createElement("button"), r=rows[i];
        btn.type="button";
        btn.className="chip";
        btn.textContent=r.start===r.end?mmss(r.focus/state.fps):mmss(r.start/state.fps)+" – "+mmss(r.end/state.fps);
        btn.setAttribute("aria-current",String(i===index));
        btn.onclick=()=>{ list.selectedIndex=i; jump(); };
        group.append(btn);
      }
      const card=document.createElement("button");
      card.type="button"; card.className="chip";
      card.textContent=t("Descargar ficha");
      card.onclick=async()=>{
        card.disabled=true;
        const clips=indices.map(i=>({...rows[i]}));
        try { await exportPlayerReview(label,clips); }
        catch { toast(t("No se pudo crear la ficha. Comprueba el vídeo y vuelve a intentarlo."),6000); }
        finally { card.disabled=false; }
      };
      group.append(card);
      const summary=reviewedSummary(label,indices.map(i=>rows[i]));
      if (summary) {
        const metrics=document.createElement("div");
        metrics.className="reviewSummary";
        metrics.innerHTML=summary;
        group.append(metrics);
      }
      $("idGroups").append(group);
    }
    const manual=rows[index]?.manual===true;
    $("idExtend").hidden=!manual;
    $("idReturn1").hidden=$("idReturn2").hidden=!manual;
    $("idCompare").hidden=!originOf(rows[index]);
    showEvidence(rows[index]);
    $("idRemove").hidden=!manual;
    for (const id of ["idYes","idNo","idUndo"]) $(id).hidden=manual;
    $("idUndo").disabled=!rows[index]?.decision;
    $("idNext").disabled=!pending;
    status.textContent=saved ? (rows.length ? t("Pendientes")+"  "+pending+" / "+rows.length : "") : t("Sin guardar en este navegador");
    drawOverlay();
  };
  state.refreshReview=refresh;
  function persist(rebuild=true) {
    try { localStorage.setItem(key,JSON.stringify(rows)); saved=true; } catch { saved=false; }
    if (rebuild) refresh();
    else if (!saved) status.textContent=t("Sin guardar en este navegador");
  }
  $("idNote").oninput=()=>{
    rows[list.selectedIndex].note=$("idNote").value;
    persist(false);
  };
  function validate(items) {
    if (!Array.isArray(items) || !items.length || items.length>500) throw Error();
    const clean=[];
    for (const {track,start,end,focus,original,display,box,decision=0,note="",manual=false,sourceFocus} of items) {
      if (typeof manual!=="boolean" || typeof display!=="string" ||
          (manual && (start!==end || decision!==1 || !display.includes("#"))) ||
          typeof note!=="string" || note.length>400 || ![start,end,focus].every(Number.isInteger) ||
          !/^(?:[AB]#[1-9]\d?|C\d{2,4})$/.test(display) || start<0 || start>focus || focus>end ||
          end>=state.rawBoxes.length || ![0,1,2].includes(decision) || !Array.isArray(box) || box.length!==4 ||
          clean.some(a=>((track!==null && a.track===track) || a.display===display) && start<=a.end && end>=a.start)) throw Error();
      if (track===null) {
        if (!manual || original!=="" || !validBox(box)) throw Error();
      } else {
        const row=state.data.tracks[track];
        if (!Number.isInteger(track) || !row || row.role!=="player" || row.label!==original ||
            (!manual && display.includes("#") && display[0]!==row.team) ||
            !state.rawBoxes[focus]?.some(b=>b[0]===track && box.every((x,j)=>x===b[j+1]))) throw Error();
      }
      if (sourceFocus!==undefined && (!Number.isInteger(sourceFocus) || sourceFocus<0 || manual ||
          start!==end || sourceFocus>=focus || focus-sourceFocus>2*state.fps+1.5)) throw Error();
      clean.push({track,start,end,focus,original,display,box,decision,note,manual,sourceFocus});
    }
    return clean.sort((a,b)=>a.start-b.start);
  }
  function jump() {
    const row=rows[list.selectedIndex];
    if (!row) return;
    video.pause();
    seekFrame(row.focus);
    refresh();
  }
  function validBox([x,y,u,v]) {
    const {width,height}=state.data.meta;
    return [x,y,u,v].every(Number.isInteger) && x>=0 && y>=0 && u<=width && v<=height && u-x>=4 && v-y>=8;
  }
  let draft=null;
  function cancelMark() {
    draft=null;
    overlay.style.cursor="";
    $("idDraw").textContent=t("Marcar a mano");
    previousTrack=undefined;
  }
  $("idDraw").onclick=()=>{
    if (draft) cancelMark();
    else {
      video.pause();
      draft={focus:state.frame};
      overlay.style.cursor="crosshair";
      $("idDraw").textContent=t("Cancelar marca");
      $("idTeam").value=state.data.tracks[state.selected]?.team==="B"?"B":"A";
      $("idNumber").value="";
    }
    drawOverlay();
  };
  overlay.addEventListener("click",e=>{
    if (!draft) return;
    e.stopImmediatePropagation();
    const r=overlay.getBoundingClientRect(), {width,height}=state.data.meta;
    const x=Math.round((e.clientX-r.left)*width/r.width), y=Math.round((e.clientY-r.top)*height/r.height);
    if (!draft.point || draft.box) draft={focus:state.frame,point:[x,y]};
    else {
      const [a,b]=draft.point;
      const box=[Math.min(a,x),Math.min(b,y),Math.max(a,x),Math.max(b,y)];
      if (!validBox(box)) { status.textContent=t("Amplía el recuadro del jugador"); return; }
      draft.box=box;
      status.textContent="";
      $("idNumber").focus({preventScroll:true});
    }
    drawOverlay();
  },true);
  function currentDetection() {
    if (draft) return draft.box ? {...draft,track:null,player:{label:""}} : null;
    const track=state.selected, player=state.data.tracks[track];
    if (player?.role!=="player" || !["A","B"].includes(player.team)) return null;
    const f=state.frame;
    for (const focus of [f,f-1,f+1]) {
      const boxes=state.rawBoxes[focus]?.filter(b=>b[0]===track);
      if (boxes?.length===1) return {track,player,focus,box:boxes[0].slice(1,5)};
    }
    return null;
  }
  $("idTeam").replaceChildren(...["A","B"].map(k=>new Option(k+" · "+teamName(k),k)));
  let previousTrack;
  function showSelection() {
    if (!panel.open) return;
    if (draft && (!video.paused || draft.focus!==state.frame)) cancelMark();
    if (!draft && previousTrack!==state.selected) {
      previousTrack=state.selected;
      $("idTeam").value=state.data.tracks[state.selected]?.team || "";
      $("idNumber").value="";
    }
    const selected=video.paused && currentDetection();
    const text=draft ? (draft.box?t("Recuadro manual"):draft.point?t("Toca la esquina opuesta"):t("Toca una esquina del recuadro del jugador")) :
      selected ? selected.player.label+" · "+mmss(selected.focus/state.fps) : t("Pausa y selecciona un jugador visible");
    if ($("idSelected").textContent!==text) $("idSelected").textContent=text;
    $("idAdd").disabled=!selected;
  }
  $("idAdd").onclick=()=>{
    const item=currentDetection(), number=$("idNumber").valueAsNumber;
    if (!item || !video.paused) return;
    if (!Number.isInteger(number) || number<1 || number>99) {
      status.textContent=t("Introduce un dorsal del 1 al 99");
      return;
    }
    const {track,player,focus,box}=item, display=$("idTeam").value+"#"+number;
    const existing=rows.findIndex(r=>r.start<=focus && focus<=r.end && ((track!==null && r.track===track) || r.display===display));
    if (existing>=0) {
      if (draft) cancelMark();
      list.selectedIndex=existing;
      jump();
      status.textContent=t("Ya hay un tramo para esa pista o dorsal en este instante");
      return;
    }
    try {
      rows=validate([...rows,{track,focus,box,start:focus,end:focus,display,original:player.label,decision:1,manual:true}]);
    } catch { status.textContent=t("No se pudo añadir el fotograma"); return; }
    if (draft) cancelMark();
    persist();
    list.selectedIndex=rows.findIndex(r=>r.focus===focus && r.display===display);
    jump();
    $("idNote").focus({preventScroll:true});
  };
  $("idExtend").onclick=()=>{
    const anchor=rows[list.selectedIndex];
    const info={};
    const found=proponerContinuidad(anchor,state.rawBoxes,state.data.tracks,state.fps,rows,info);
    if (!found.length) {
      status.textContent=info.occlusion ? t("Hay recuadros cercanos o superpuestos. Marca al jugador cuando se vea separado.") :
        t("Sin continuidad clara o tramo ya revisado");
      return;
    }
    try { rows=validate([...rows,...found]); }
    catch { status.textContent=t("No se pudieron añadir los tramos"); return; }
    persist();
    list.selectedIndex=rows.findIndex(r=>r.focus===found[0].focus && r.display===anchor.display);
    jump();
    status.textContent=t("Revisa los extremos antes de aceptar cada tramo")+" · "+found.length;
  };
  function originOf(row) {
    if (!row || row.manual || row.start!==row.end) return null;
    return rows.find(r=>r.manual && r.display===row.display && r.focus===row.sourceFocus);
  }
  function reading(row) {
    if (!row || row.track===null || !row.display.includes("#")) return null;
    const player=state.data.tracks[row.track];
    if (player.pname_src!=="dorsal") return null;
    const [name,sure]=identidadTemporal(player,row.focus);
    const number=sure && /^#?([1-9]\d?)(?:\s|$)/.exec(name||"");
    return number ? {number:number[1],conflict:row.display.split("#")[1]!==number[1]} : null;
  }

  let currentPair=null;
  function showEvidence(row) {
    const read=reading(row), note=$("idReading");
    note.hidden=!read;
    note.classList.toggle("conflict",!!read?.conflict);
    note.textContent=read ? t("Dorsal del análisis")+" · #"+read.number+
      (read.conflict ? " · "+t("No coincide con la etiqueta. Comprueba el vídeo.") : "") : "";
    const origin=originOf(row), wrap=$("idPair"), images=$("idPairImages"), msg=$("idPairState");
    const resetSamples=()=>{
      $("idNearby").hidden=true;
      $("idNearby").disabled=false;
      $("idNearbyImages").replaceChildren();
      $("idNearbyState").textContent="";
    };
    if (!panel.open || !origin) {
      resetSamples();
      currentPair=null;
      wrap.hidden=true;
      images.replaceChildren();
      return;
    }
    const token=JSON.stringify([origin.focus,origin.box,row.focus,row.box,row.display]);
    if (currentPair?.token===token) return;
    resetSamples();
    const request=currentPair={token};
    wrap.hidden=false;
    images.replaceChildren();
    msg.textContent=t("Ampliando los dos fotogramas…");
    renderPair(origin,row,request).catch(()=>{
      if (currentPair!==request) return;
      currentPair=null;
      msg.textContent=t("No se pudieron ampliar las imágenes. Revisa el vídeo.");
    });
  }

  async function evidenceCrop(source,waitFor,item,color) {
    const w=source.videoWidth,h=source.videoHeight;
    if (w!==state.data.meta.width || h!==state.data.meta.height) throw Error();
    const time=(item.focus+.5)/state.fps;
    await waitFor("seeked",()=>{source.currentTime=time;});
    if (Math.abs(source.currentTime-time)>1/state.fps || source.readyState<2) throw Error();
    const [x,y,u,v]=item.box;
    const canvas=document.createElement("canvas");
    canvas.width=240; canvas.height=264;
    const ctx=canvas.getContext("2d");
    const scale=Math.min(192/(u-x),216/(v-y));
    const dx=120-(x+u)*scale/2,dy=132-(y+v)*scale/2;
    ctx.drawImage(source,dx,dy,w*scale,h*scale);
    ctx.strokeStyle=color;
    ctx.lineWidth=2;
    ctx.strokeRect(dx+x*scale-4,dy+y*scale-4,(u-x)*scale+8,(v-y)*scale+8);
    return canvas;
  }

  $("idNearby").onclick=async()=>{
    const request=currentPair, row=rows[list.selectedIndex];
    if (!request || !originOf(row)) return;
    const items=muestrasCercanas(row,state.rawBoxes,state.data.tracks,state.fps,rows);
    const msg=$("idNearbyState"), btn=$("idNearby");
    if (!items.length) {
      msg.textContent=t("No hay continuidad suficiente para mostrar otros instantes.");
      return;
    }
    const {source,waitFor}=reviewDecoder();
    btn.disabled=true;
    msg.textContent=t("Preparando la secuencia…");
    const results=[];
    try {
      await waitFor("loadedmetadata",()=>{source.src=video.currentSrc || video.src;});
      for (const item of items) {
        if (currentPair!==request) return;
        const canvas=await evidenceCrop(source,waitFor,item,"#d4dfe8");
        const button=document.createElement("button");
        button.type="button";
        const [x,y,u,v]=item.box;
        if (u-x>=16 && v-y>=45 && x>=0 && y>=0 && u<=source.videoWidth && v<=source.videoHeight) {
          const patch=document.createElement("canvas");
          patch.width=patch.height=24;
          const ctx=patch.getContext("2d");
          ctx.drawImage(source,x+.16*(u-x),y+.12*(v-y),.68*(u-x),.35*(v-y),0,0,24,24);
          button.dataset.detail=detalleCamiseta(ctx.getImageData(0,0,24,24).data).toFixed(1);
        }
        const dt=(item.focus-row.focus)/state.fps;
        const text=(dt>0?"+":"")+dt.toFixed(2)+" s";
        button.append(canvas,document.createTextNode(text));
        button.onclick=()=>{video.pause(); seekFrame(item.focus);};
        results.push(button);
      }
      if (currentPair!==request) return;
      const best=results.slice().sort((a,b)=>(Number(b.dataset.detail)||0)-(Number(a.dataset.detail)||0))[0];
      if (Number(best.dataset.detail)>=18) {
        best.classList.add("idDetail");
        const badge=document.createElement("strong");
        badge.textContent=t("Mayor contraste");
        best.append(badge);
      }
      $("idNearbyImages").replaceChildren(...results);
      msg.textContent=t("Toca una imagen para verla en el vídeo. La etiqueta solo se aplica al candidato.");
      btn.hidden=true;
    } catch {
      if (currentPair===request) msg.textContent=t("No se pudieron ampliar las imágenes. Revisa el vídeo.");
    } finally {
      if (currentPair===request) btn.disabled=false;
      source.removeAttribute("src"); source.load();
    }
  };

  async function renderPair(origin,row,request) {
    const {source,waitFor}=reviewDecoder();
    const figures=[];
    try {
      await waitFor("loadedmetadata",()=>{source.src=video.currentSrc || video.src;});
      const w=source.videoWidth,h=source.videoHeight;
      if (w!==state.data.meta.width || h!==state.data.meta.height) throw Error();
      for (const item of [origin,row]) {
        if (currentPair!==request) return;
        const canvas=await evidenceCrop(source,waitFor,item,item===origin?"#68f3c1":"#ffd279");
        const fig=document.createElement("figure"), caption=document.createElement("figcaption");
        caption.textContent=(item===origin?t("Origen"):t("Candidato"))+" · "+mmss(item.focus/state.fps);
        canvas.setAttribute("aria-label",caption.textContent);
        fig.append(caption,canvas);
        figures.push(fig);
      }
      if (currentPair!==request) return;
      $("idPairImages").replaceChildren(...figures);
      $("idNearby").hidden=false;
      $("idPairState").textContent=row.display+" · "+t("Comprueba el dorsal y la equipación en ambas imágenes.");
    } finally {source.removeAttribute("src"); source.load();}
  }
  $("idCompare").onclick=()=>{
    const origin=originOf(rows[list.selectedIndex]);
    if (origin) { video.pause(); seekFrame(origin.focus); }
  };
  for (const seconds of [1,2]) $("idReturn"+seconds).onclick=async()=>{
    const anchor=rows[list.selectedIndex];
    const args=[anchor,state.rawBoxes,state.data.tracks,state.fps,seconds];
    let candidate=proponerReaparicion(...args), visual=false;
    if (!candidate) {
      const extra=proponerReaparicion(...args,true);
      if (extra) {
        $("idReturn1").disabled=$("idReturn2").disabled=true;
        status.textContent=t("Comparando equipaciones…");
        try {
          visual=await compararEquipacion(anchor,extra);
          if (visual) candidate=extra;
        } catch {
          status.textContent=t("No se pudo comparar la equipación en el vídeo.");
          return;
        } finally { $("idReturn1").disabled=$("idReturn2").disabled=false; }
        if (anchor!==rows[list.selectedIndex] || !panel.open) return;
      }
    }
    if (!candidate) {
      status.textContent=t("Sin candidato claro. Busca al jugador en el vídeo y márcalo a mano.");
      return;
    }
    try { rows=validate([...rows,candidate]); }
    catch {
      status.textContent=t("No se pudo añadir el fotograma");
      return;
    }
    persist();
    list.selectedIndex=rows.findIndex(r=>r.focus===candidate.focus && r.display===candidate.display);
    jump();
    status.textContent=visual ? t("Movimiento y equipación compatibles. Comprueba el dorsal antes de aceptar.") :
      t("Candidato por movimiento. Alterna Ver origen y Ver fotograma antes de aceptar.");
  };
  $("idRemove").onclick=()=>{
    const i=list.selectedIndex;
    if (!rows[i]?.manual || !confirm(t("¿Eliminar este fotograma y su nota de la ficha?"))) return;
    rows.splice(i,1);
    list.selectedIndex=Math.max(0,Math.min(i,rows.length-1));
    persist();
  };
  picker.onchange=async()=>{
    const file=picker.files[0];
    if (!file) return;
    picker.disabled=true;
    try {
      if (file.size>2000000) throw Error();
      const report=JSON.parse(await file.text());
      const portable=report.format===format;
      if (report.video!==state.data.meta.video || (report.format!==undefined && !portable) ||
          (portable && (report.frames!==state.n || report.fps!==state.fps))) throw Error();
      const incoming=validate(report.aliases);
      if (!portable && incoming.some(r=>r.manual)) throw Error();
      const same=(a,b)=>a.manual===b.manual && a.track===b.track && a.start===b.start && a.end===b.end &&
        a.focus===b.focus && a.display===b.display && a.box.every((v,i)=>v===b.box[i]);
      // Un informe de propuestas no puede aprobar etiquetas en nombre del entrenador.
      for (const r of incoming) {
        const previous=rows.find(a=>same(a,r));
        if (!portable || !r.note) r.note=previous?.note || "";
        if (!portable || !r.decision) r.decision=previous?.decision || 0;
      }
      const conflicts=rows.filter(a=>(a.decision || a.note) && !incoming.some(b=>same(a,b) && (!a.decision || a.decision===b.decision) && (!a.note || a.note===b.note)));
      if (conflicts.length && !confirm(t("Se cambiarán o perderán notas o decisiones locales. ¿Continuar?")+" ("+conflicts.length+")")) return;
      rows=incoming;
      list.replaceChildren();
      persist();
      jump();
    } catch { status.textContent=t("Revisión incompatible con este análisis"); }
    finally { picker.value=""; picker.disabled=false; }
  };
  for (const [id,value] of [["idYes",1],["idNo",2],["idUndo",0]]) {
    $(id).onclick=()=>{
      const row=rows[list.selectedIndex];
      if (value===1 && reading(row)?.conflict &&
          !confirm(t("El dorsal leído es distinto. ¿Aceptar la etiqueta de todos modos?"))) return;
      row.decision=value;
      persist();
    };
  }
  $("idNext").onclick=()=>{
    for (let step=1;step<=rows.length;step++) {
      const i=(list.selectedIndex+step)%rows.length;
      if (!rows[i].decision) { list.selectedIndex=i; jump(); break; }
    }
  };
  $("idJump").onclick=list.onchange=jump;
  $("idPlay").onclick=()=>{
    const row=rows[list.selectedIndex];
    const neighbour=rows.find(other=>other!==row && other.display===row.display &&
      Math.min(Math.abs(other.end-row.start),Math.abs(row.end-other.start))<=12);
    const cut=neighbour ? Math.max(neighbour.start,row.start) : row.focus;
    seekFrame(Math.max(0,cut-Math.round(2*state.fps)));
    video.play().catch(()=>{ video.pause(); });
  };
  panel.ontoggle=()=>{ if (!panel.open && draft) cancelMark(); showEvidence(rows[list.selectedIndex]); drawOverlay(); };
  for (const event of ["play","pause"]) video.addEventListener(event,showSelection);
  state.identityOverlay=(ctx,f,s)=>{
    if (!panel.open) return;
    showSelection();
    if (draft?.point) {
      const [x,y,u,v]=draft.box || draft.point;
      ctx.save();
      ctx.strokeStyle="#ffda59"; ctx.lineWidth=3;
      if (draft.box) ctx.strokeRect(x*s,y*s,(u-x)*s,(v-y)*s);
      else ctx.strokeRect(x*s-5,y*s-5,10,10);
      ctx.restore();
    }
    for (const [i,r] of rows.entries()) {
      if (f<r.start || f>r.end) continue;
      const selected=rows[list.selectedIndex];
      if (i!==list.selectedIndex && r.decision!==1 && r.display!==selected?.display) continue;
      const b=r.manual ? [r.track,...r.box] : state.data.boxes[f]?.find(b=>b[0]===r.track);
      if (!b) continue;
      const label=r.decision===1 ? r.display : r.decision===2 ? r.original : r.display+" ?";
      ctx.save();
      ctx.font="bold 14px system-ui";
      ctx.textAlign="left"; ctx.textBaseline="middle";
      const w=ctx.measureText(label).width+14;
      const x=Math.max(0,Math.min(b[1]*s,state.data.meta.width*s-w)), y=Math.max(0,b[2]*s-23);
      ctx.strokeStyle=ctx.fillStyle=r.decision===1?"#68f3c1":r.decision===2?"#eeeeee":"#ffd279";
      ctx.lineWidth=2;
      ctx.strokeRect(b[1]*s,b[2]*s,(b[3]-b[1])*s,(b[4]-b[2])*s);
      ctx.fillRect(x,y,w,22); ctx.fillStyle="#101820"; ctx.fillText(label,x+7,y+11);
      ctx.restore();
    }
  };
  try { const raw=localStorage.getItem(key); if (raw && raw!=="[]") { rows=validate(JSON.parse(raw)); refresh(); } }
  catch { status.textContent=t("Revisión incompatible con este análisis"); }
}

function setupCalibrationReview() {
  const panel = $("calReview"), picker = $("calFile"), mode = $("calMode");
  if (!panel || qs("laboratorio") !== "1") return;
  panel.hidden = false;
  panel.open = true;
  const jump = f => { video.pause(); seekFrame(f); };
  panel.ontoggle = () => drawOverlay();
  mode.onchange = () => drawOverlay();
  $("calTrack").onchange = () => {
    calibrationPreview.selected = $("calTrack").value === "" ? null : Number($("calTrack").value);
    drawOverlay();
  };
  $("calPitch").onclick = event => {
    const radar = calibrationPreview?.radar;
    if (!radar) return;
    const rect = event.currentTarget.getBoundingClientRect();
    let best = null, distance = 14;
    for (const point of radar.points) {
      const d = Math.hypot(event.clientX-rect.left-point.x, event.clientY-rect.top-point.y);
      if (d < distance) { best = point; distance = d; }
    }
    if (!best) return;
    calibrationPreview.selected = best.id;
    jump(radar.sample);
  };
  $("calNext").onclick = () => {
    const frames = calibrationPreview.samples;
    jump(frames.find(n=>n>state.frame) ?? frames[0]);
  };
  $("calPrev").onclick = () => {
    const frames = calibrationPreview.samples;
    jump(frames.findLast(n=>n<state.frame) ?? frames.at(-1));
  };
  $("calMax").onclick = () => {
    calibrationPreview.selected = null;
    jump(calibrationPreview.peak);
  };
  video.addEventListener("pause",()=>{ if (calibrationPreview) drawOverlay(); });
  $("calStart").onclick = () => jump(calibrationPreview.first);
  $("calGap").onclick = () => {
    const gaps = calibrationPreview.gaps;
    jump(gaps.find(f => f > state.frame) ?? gaps[0]);
  };
  $("calLongest").onclick = () => jump(calibrationPreview.longest.start);
  $("calResume").onclick = () => {
    const gap = calibrationPreview.missing.get(state.frame);
    if (gap && gap.end < calibrationPreview.end) jump(gap.end+1);
  };
  picker.onchange = async () => {
    const file = picker.files[0];
    if (!file) return;
    picker.disabled = true;
    calibrationPreview = null;
    $("calControls").hidden = true;
    $("calPositions").hidden = true;
    $("calFrame").textContent = "";
    $("calNotice").textContent = "";
    try {
      if (file.size > 20 * 1024 * 1024) throw Error();
      const r = JSON.parse(await file.text()).review;
      const meta = state.data.meta;
      if (r?.format !== "pizarra-calibration-1" || r.clip !== state.id ||
          r.width !== meta.width || r.height !== meta.height || r.frames !== state.n ||
          !Number.isFinite(r.fps) || Math.abs(r.fps-state.fps) > .001 ||
          r.pitch?.[0] !== PITCH.L || r.pitch?.[1] !== PITCH.W ||
          !Number.isInteger(r.start) || !Number.isInteger(r.end) ||
          r.start < 0 || r.end >= state.n || r.start > r.end) throw Error();
      const rows = new Map(), gaps = [];
      for (const [k,row] of Object.entries(r.rows)) {
        const f = Number(k);
        if (!Number.isInteger(f) || String(f)!==k || f<r.start || f>r.end ||
            !["direct","reference","interpolated"].includes(row.origin)) throw Error();
        const entry = {origin: row.origin};
        for (const name of ["current","robust"]) {
          const H = row[name];
          if (!Array.isArray(H) || H.length!==9 || !H.every(Number.isFinite)) throw Error();
          entry[name] = homInv(H);
          if (!entry[name]?.every(Number.isFinite)) throw Error();
        }
        entry.positions = comparePlayerFeet(state.rawBoxes[f] || [],state.data.tracks,row,meta);
        rows.set(f,entry);
      }
      if (!rows.size) throw Error();
      let first;
      for (let f=r.start; f<=r.end; f++) {
        if (rows.has(f)) first ??= f;
        else if (f===r.start || rows.has(f-1)) gaps.push(f);
      }
      const samples = [...rows.keys()].filter(f=>rows.get(f).positions.pairs.length).sort((a,b)=>a-b);
      const peak = samples.reduce((best,f)=>best==null || rows.get(f).positions.pairs[0].delta >
        rows.get(best).positions.pairs[0].delta ? f : best,null);
      const missing = new Map();
      let longest = null;
      for (const start of gaps) {
        let end = start;
        while (end < r.end && !rows.has(end+1)) end++;
        const gap = {start,end,length:end-start+1};
        if (!longest || gap.length > longest.length) longest = gap;
        for (let f=start; f<=end; f++) missing.set(f,gap);
      }
      $("calLongest").disabled = !longest;
      calibrationPreview = {rows,gaps,missing,longest,first,start:r.start,end:r.end,samples,peak,selected:null};
      for (const id of ["calNext","calPrev","calMax"]) $(id).disabled = !samples.length;
      $("calGap").disabled = gaps.length===0;
      $("calControls").hidden = false;
      $("calNotice").textContent = rows.size+" de "+(r.end-r.start+1)+" fotogramas con proyección · "+gaps.length+" huecos · "+samples.length+" con jugadores comparables";
      mode.value = "robust";
      jump(samples[0] ?? first);
    } catch {
      calibrationPreview = null;
      $("calControls").hidden = true;
      $("calPositions").hidden = true;
      $("calNotice").textContent = "No se pudo cargar la comparación. Comprueba el partido, el formato y la duración.";
    } finally {
      picker.value = "";
      picker.disabled = false;
      drawOverlay();
    }
  };
}

function drawComparisonRadar(preview, f, row, mode, ctxVideo, scale) {
  preview.radar = null;
  const panel = $("calPositions");
  panel.hidden = mode==="off";
  if (panel.hidden) return;
  const {ctx,w,h} = fitCanvas($("calPitch"));
  const P = drawPitch(ctx,0,0,w,h,{dim:true});
  // En reproducción, el mapa conserva la hora de la última muestra real
  // solo hasta la siguiente detección programada. Nunca cruza un hueco.
  let sample = f;
  if (row && !video.paused && !row.positions.pairs.length && !state.rawBoxes[f]?.length) {
    for (let j=f-1;j>=f-Math.ceil(state.fps*.08);j--) {
      if (!preview.rows.has(j)) break;
      if (state.rawBoxes[j]?.length) { sample=j; break; }
    }
  }
  const pos = preview.rows.get(sample)?.positions;
  const pairs = pos?.pairs || [];
  const picker = $("calTrack");
  $("calPick").hidden = !pairs.length;
  const chosen = preview.selected===null ? pairs[0] : pairs.find(p=>p.id===preview.selected);
  const signature = [preview.selected,...pairs.map(p=>p.id)].join(",");
  if (picker.dataset.ids!==signature) {
    picker.replaceChildren(new Option("Mayor diferencia del instante",""),
      ...pairs.map(p=>new Option("Pista "+(p.id+1),String(p.id))));
    if (!chosen && preview.selected!==null) picker.add(new Option("Pista "+(preview.selected+1)+" · sin dato",String(preview.selected)));
    picker.dataset.ids = signature;
  }
  if (!pairs.length) {
    $("calCount").textContent = row ? "Sin detecciones comparables" : "Sin proyección para este instante";
    $("calDetails").textContent = pos ? (pos.outside+pos.missing)+" recuadros excluidos" : "";
    return;
  }
  picker.value = preview.selected===null ? "" : String(preview.selected);
  $("calCount").textContent = "Fotograma "+sample+" · "+pairs.length+" comparables · "+
    (pos.outside+pos.missing)+" excluidos";
  const coords = p => p.map(n=>fmt(n,2)).join(" / ")+" m";
  $("calDetails").textContent = !chosen ? "Pista seleccionada sin datos en este instante." :
    "Pista "+(chosen.id+1)+" · ○ Anterior X / Y  "+coords(chosen.current)+
    "\n● Estabilizada X / Y  "+coords(chosen.robust)+"\nDiferencia  "+fmt(chosen.delta,2)+" m";
  preview.radar = {sample,points:[]};
  for (const p of pairs) {
    for (const name of ["current","robust"]) {
      const [x,y] = P(...p[name]);
      preview.radar.points.push({id:p.id,x,y});
      ctx.beginPath();
      ctx.arc(x,y,name==="current"?6:3,0,2*Math.PI);
      ctx.lineWidth = 2;
      if (name==="current") { ctx.strokeStyle="#ffa648"; ctx.stroke(); }
      else { ctx.fillStyle="#49deff"; ctx.fill(); }
    }
  }
  if (!chosen) return;
  const [x,y] = P(...chosen.robust);
  ctx.strokeStyle="#fff"; ctx.beginPath(); ctx.arc(x,y,10,0,2*Math.PI); ctx.stroke();
  if (sample===f) {
    ctxVideo.save();
    ctxVideo.strokeStyle="#fff"; ctxVideo.lineWidth=2; ctxVideo.beginPath();
    ctxVideo.arc(chosen.foot[0]*scale,chosen.foot[1]*scale,8,0,2*Math.PI);
    ctxVideo.stroke();
    const [,left,top,right,bottom] = state.rawBoxes[f].find(b=>b[0]===chosen.id);
    ctxVideo.shadowColor = "#000";
    ctxVideo.shadowBlur = 3;
    ctxVideo.strokeRect(left*scale,top*scale,(right-left)*scale,(bottom-top)*scale);
    const text = "Pista "+(chosen.id+1);
    ctxVideo.font = "bold 12px system-ui";
    const width = ctxVideo.measureText(text).width+12;
    const x = Math.max(0,Math.min(chosen.foot[0]*scale-width/2,state.data.meta.width*scale-width));
    const y = Math.max(0,top*scale-21);
    ctxVideo.fillStyle = "#101820";
    ctxVideo.fillRect(x,y,width,20);
    ctxVideo.fillStyle = "#fff";
    ctxVideo.textAlign = "left";
    ctxVideo.textBaseline = "middle";
    ctxVideo.fillText(text,x+6,y+10);
    ctxVideo.restore();
  }
}

function drawCalibrationReview(ctx, f, s, meta) {
  const preview = calibrationPreview;
  if (!preview || !$("calReview").open) return false;
  const mode = $("calMode").value;
  const row = preview.rows.get(f);
  const label = row ? {direct:"Directa",reference:"Transferida desde otro instante",interpolated:"Interpolada"}[row.origin]
    : (f<preview.start || f>preview.end ? "Fuera del intervalo" : "Sin calibración");
  const gap = preview.missing.get(f);
  $("calResume").hidden = !gap || gap.end===preview.end;
  $("calFrame").textContent = "Fotograma "+f+" · "+label+
    (gap ? " · "+gap.start+"–"+gap.end+" ("+fmt(gap.length/state.fps,2)+" s)" : "");
  $("calPositions").hidden = mode==="off";
  if (mode==="off") return false;
  if (row) {
    for (const name of ["current","robust"]) {
      if (mode!==name && mode!=="both") continue;
      drawPitchOnImage(ctx,row[name],s,{color:name==="current"?"#ffa648":"#49deff",
        width:2, dash:name==="current"?[7,5]:[],imgW:meta.width,imgH:meta.height});
    }
  }
  return true;
}

function drawOverlay() {
  const { ctx, w, h } = fitCanvas(overlay);
  ctx.clearRect(0, 0, w, h);
  const d = state.data, f = state.frame, s = w / d.meta.width;
  const boxes = (d.boxes[f] || []).map(b=>{
    if(!state.toggles.stable || b[0]<0) return b;
    const get=g=>d.boxes[g]?.find(q=>q[0]===b[0])?.slice(1,5);
    return [b[0],...(suavizarVista(f,get,state.fps)||b.slice(1,5)),...b.slice(5)];
  });
  const poss = d.possession[f];

  if (!drawCalibrationReview(ctx,f,s,d.meta) && state.toggles.lines && d.homs) {
    const H = d.homs.H[Math.round(f / d.homs.step)];
    const Hpi = H && homInv(H);
    if (Hpi) drawPitchOnImage(ctx, Hpi, s, { color: "rgba(159,232,112,.75)", width: 1.5, imgW: d.meta.width, imgH: d.meta.height });
  }

  if (state.toggles.trail && state.selected != null) {
    ctx.lineWidth = 2; ctx.lineCap = "round";
    for (let g = Math.max(0, f - 25); g < f; g++) {
      const a = (d.boxes[g] || []).find((b) => b[0] === state.selected);
      const b = (d.boxes[g + 1] || []).find((b) => b[0] === state.selected);
      if (!a || !b) continue;
      ctx.strokeStyle = `rgba(255,255,255,${0.15 + 0.6 * (g - f + 25) / 25})`;
      ctx.beginPath(); ctx.moveTo((a[1] + a[3]) / 2 * s, a[4] * s); ctx.lineTo((b[1] + b[3]) / 2 * s, b[4] * s); ctx.stroke();
    }
  }

  const tags = [];
  for (const [ti, x1, y1, x2, y2, code] of boxes) {
    if (ti < 0) {
      if(state.toggles.stable) continue;
      // detectado en el vídeo pero sin posición en el campo (calibración no fiable en ese momento, o track muy corto):
      // círculo de su equipo algo más tenue, sin nombre ni métricas
      const c = code === "R" ? REF_COLOR : code === "A" || code === "B" ? teamInfo(state.match, code).ui : "#d1d5db";
      const cx = (x1 + x2) / 2 * s, fy = y2 * s, rw = state.toggles.stable ? Math.max(6,w*.011) : Math.max(6, (x2 - x1) * s * 0.6);
      const gn = state.toggles.labels ? ghostName(ti, f) : null;
      ctx.globalAlpha = gn ? 1 : 0.7;
      footRing(ctx, cx, fy, rw, c, 2);
      ctx.globalAlpha = 1;
      if (gn) tags.push([cx, y1 * s, gn, c, true, false, false]);
      continue;
    }
    const t = d.tracks[ti], kit=visualKit(t,f), sel = ti === state.selected;
    if(kit==="R" && !sel) continue;
    const c=kit==="?" ? "#aebac3" : state.toggles.stable && (kit==="A" || kit==="B")
      ? d.meta.visual_kits?.[kit] || teamInfo(state.match,kit).ui : colorOf(t);
    const cx = (x1 + x2) / 2 * s, fy = y2 * s, rw = state.toggles.stable ? Math.max(6,w*.011) : Math.max(6, (x2 - x1) * s * 0.6);
    footRing(ctx, cx, fy, rw, sel ? "#fff" : c, sel ? 3 : 2);
    if (sel) { ctx.fillStyle = "rgba(255,255,255,.25)"; ctx.beginPath(); ctx.ellipse(cx, fy, rw, rw * 0.32, 0, 0, Math.PI * 2); ctx.fill(); }
    const [nmNow, sure] = nameAt(t, f);
    if (showIdentity(t,f) && ((state.toggles.labels && (nmNow || !state.unstable)) || sel)) {
      tags.push([cx, y1 * s, nmNow || nameOf(t), c, sure || !nmNow, sel, ti === poss]);
    }
  }

  placeTags(ctx, tags, s, w);
  state.identityOverlay?.(ctx,f,s);
  const b = d.ball[f];
  if (state.toggles.ball && b) {
    const bx = b[0] * s, by = b[1] * s;
    ctx.strokeStyle = b[4] ? "#facc15" : "rgba(250,204,21,.55)"; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(bx, by, 7, 0, Math.PI * 2); ctx.stroke();
    ctx.fillStyle = ctx.strokeStyle;
    ctx.beginPath(); ctx.moveTo(bx - 6, by - 20); ctx.lineTo(bx + 6, by - 20); ctx.lineTo(bx, by - 12); ctx.fill();
  }
  if (calibrationPreview && $("calReview").open) {
    drawComparisonRadar(calibrationPreview,f,calibrationPreview.rows.get(f),$("calMode").value,ctx,s);
  }
}

// Etiquetas sin solaparse: de abajo arriba, la que choca con una ya puesta sube por encima (con una línea a su
// jugador) y ninguna se sale de la imagen. La seleccionada y la del que lleva el balón tienen prioridad.
function placeTags(ctx, tags, s, w) {
  const placed = [];
  tags.sort((a, b) => (b[5] - a[5]) || (b[6] - a[6]) || (b[1] - a[1]));
  for (const [cx, topY, name, c, sure, sel, hasBall] of tags) {
    const txt = sure ? name : (window.PIZARRA_LANG === "en" ? `${name}?` : `¿${name}?`);   // probable: «¿#6?» (un «?» suelto parece un 7)
    const fs = Math.max(6, Math.min(sel ? 13 : 10, (sel ? 26 : 20) * s));
    ctx.font = `${sel ? 600 : 500} ${fs}px "SF Mono", ui-monospace, Menlo, monospace`;
    const pw = ctx.measureText(txt).width + fs * 0.9, ph = fs * 1.5;
    let bx = Math.min(Math.max(2, cx - pw / 2), w - 2 - pw), by = topY - ph - (sel ? 12 : 4);
    for (let i = 0; i < 4; i++) {
      const hit = placed.find((p) => bx < p[2] + 2 && bx + pw > p[0] - 2 && by < p[3] + 1 && by + ph > p[1] - 1);
      if (!hit) break;
      by = hit[1] - ph - 2;
    }
    by = Math.max(2, by);
    placed.push([bx, by, bx + pw, by + ph]);
    if (by + ph + 6 < topY - 4) {                          // desplazada: línea fina hasta la cabeza
      ctx.strokeStyle = c; ctx.globalAlpha = sure ? 0.8 : 0.45; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(Math.min(Math.max(bx + 4, cx), bx + pw - 4), by + ph); ctx.lineTo(cx, topY - 2); ctx.stroke();
      ctx.globalAlpha = 1;
    }
    drawNameTag(ctx, cx, topY, name, c, sure, sel, hasBall, s, bx, by);
  }

}

// Etiqueta sobre la cabeza. Un nombre probable (solo por su puesto, sin dorsal leído) va más tenue y con "?".
function drawNameTag(ctx, cx, topY, name, c, sure, sel, hasBall, s, bx0, by0) {
  const txt = sure ? name : (window.PIZARRA_LANG === "en" ? `${name}?` : `¿${name}?`);   // probable: «¿#6?» (un «?» suelto parece un 7)
  const fs = Math.max(6, Math.min(sel ? 13 : 10, (sel ? 26 : 20) * s));
  ctx.font = `${sel ? 600 : 500} ${fs}px "SF Mono", ui-monospace, Menlo, monospace`;
  const tw = ctx.measureText(txt).width, ph = fs * 1.5, pw = tw + fs * 0.9;
  const bx = bx0 ?? cx - pw / 2, by = by0 ?? topY - ph - (sel ? 12 : 4);
  cx = bx + pw / 2;
  ctx.fillStyle = sel ? "#fff" : c; ctx.globalAlpha = sel ? 1 : sure ? 0.92 : 0.5;
  roundRect(ctx, bx, by, pw, ph, 3); ctx.fill();
  if (sel) { ctx.beginPath(); ctx.moveTo(cx - 5, by + ph); ctx.lineTo(cx + 5, by + ph); ctx.lineTo(cx, by + ph + 6); ctx.fill(); }
  ctx.globalAlpha = sel || sure ? 1 : 0.85;
  ctx.fillStyle = sel ? "#000" : inkOn(c); ctx.textBaseline = "middle"; ctx.textAlign = "center";
  ctx.fillText(txt, cx, by + ph / 2 + 0.5);
  ctx.globalAlpha = 1;
  if (hasBall && !sel) { ctx.strokeStyle = inkOn(c) === "#ffffff" ? "#fff" : "#000"; ctx.lineWidth = 1.5; roundRect(ctx, bx, by, pw, ph, 3); ctx.stroke(); }
}

// El análisis procesa 1 de cada N fotogramas: los intermedios llegan sin recuadros. Se rellenan interpolando
// cada jugador entre el fotograma analizado anterior y el siguiente (si no, los recuadros parpadearían).
function fillBoxGaps(boxes, maxGap = 3) {
  let prev = -1;
  for (let i = 0; i < boxes.length; i++) {
    if (!boxes[i] || !boxes[i].length) continue;
    if (prev >= 0 && i - prev > 1 && i - prev <= maxGap) {
      const A = new Map(boxes[prev].map((b) => [b[0], b])), B = boxes[i];
      for (let g = prev + 1; g < i; g++) {
        const t = (g - prev) / (i - prev);
        boxes[g] = B.filter((b) => b[0]<0 && A.has(b[0])).map((b) => {
          const a = A.get(b[0]);
          return b.map((v, k) => (k >= 1 && k <= 4 && typeof v === "number" ? a[k] + (v - a[k]) * t : (t < 0.5 ? a[k] : v)));
        });
      }
    }
    prev = i;
  }
}

// ---------- minimapa ----------
function insidePitch(p) {
  return p.every(Number.isFinite) && p[0]>=0 && p[0]<=PITCH.L && p[1]>=0 && p[1]<=PITCH.W;
}
function liveLabel(t,f) {
  const [label,sure] = nameAt(t,f);
  return label ? label+(sure ? "" : " ?") : t.label;
}
let minimapHits = [];
function hexA(hex, a) {
  const n = parseInt(hex.slice(1), 16);
  return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${a})`;
}
/** Control del espacio (espacio.js) sobre el campo, con los jugadores vistos en este instante. */
function drawSpace(ctx, P, onPitch, f) {
  const d = state.data, nota = $("liveSpace");
  nota.hidden = !state.toggles.space;
  if (!state.toggles.space) return;
  if (teamsDoubtful(d.meta, state.match)) { nota.innerHTML = teamsNote(state.id); return; }
  const H = d.homs?.H[Math.round(f / d.homs.step)], Hpi = H && homInv(H), dt = Math.round(state.fps * 0.2);
  const jug = onPitch.filter((o) => !o.est || o.between).map(({ t, p }) => {
    const v = t.v?.[trackAt(t, f)] != null, a = v && posAt(t, f - dt), b = v && posAt(t, f + dt), s = (2 * dt) / state.fps;
    return { team: visualKit(t, f), x: p[0], y: p[1], vx: a && b ? (b[0] - a[0]) / s : 0, vy: a && b ? (b[1] - a[1]) / s : 0 };
  });
  const r = Hpi && Espacio.calcular(jug, { L: PITCH.L, W: PITCH.W, visto: Espacio.enPlano(H, Hpi, d.meta.width, d.meta.height) });
  if (!r) {
    nota.textContent = Hpi ? `Espacio: hacen falta ${Espacio.MIN_JUG} jugadores de cada equipo a la vista.` : "Espacio: en este momento no se reconoce el campo.";
    return;
  }
  const col = { A: teamInfo(state.match, "A").ui, B: teamInfo(state.match, "B").ui };
  // un píxel por celda y se amplía con suavizado: sin cuadrícula ni costuras
  const c = state.spaceCanvas ||= document.createElement("canvas"); c.width = r.nx; c.height = r.ny;
  const g = c.getContext("2d"), im = g.createImageData(r.nx, r.ny), rgb = (h) => [1, 3, 5].map((k) => parseInt(h.slice(k, k + 2), 16)), [ca, cb] = [rgb(col.A), rgb(col.B)];
  r.p.forEach((q, k) => { if (!Number.isNaN(q)) im.data.set([...(q >= 0.5 ? ca : cb), 255 * Math.min(0.7, 0.1 + 1.2 * Math.abs(q - 0.5))], 4 * k); });
  g.putImageData(im, 0, 0);
  const [x0, y0] = P(0, 0), [x1, y1] = P(PITCH.L, PITCH.W);
  ctx.save(); ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = "high"; ctx.drawImage(c, x0, y0, x1 - x0, y1 - y0); ctx.restore();
  nota.innerHTML = `<b>Espacio</b> ${esc(teamName("A"))} ${fmt(r.A)} % · ${esc(teamName("B"))} ${fmt(r.B)} % <span class="badge">beta</span> <span class="muted">De lo que ve la cámara (${fmt(100 * r.visto)} % del campo), quién llegaría antes.</span>`;
}

function drawMinimap() {
  const { ctx, w, h } = fitCanvas(minimap);
  const d = state.data, f = state.frame;
  const P = drawPitch(ctx, 0, 0, w, h);
  const detected = new Set((state.rawBoxes?.[f] || []).map(b=>b[0]));
  const showEst = $("liveEstimates").checked;
  const stable=state.toggles.stable;
  const visible=new Set((d.boxes[f]||[]).map(b=>b[0]));
  const onPitch = [];
  let outside = 0, hidden = 0;
  d.tracks.forEach((t,i) => {
    if(stable && (!visible.has(i) || visualKit(t,f)==="R")) return;
    const p = stable ? suavizarVista(f,g=>posAt(t,g),state.fps,true) : posAt(t,f);
    if (!p) return;
    if (!insidePitch(p)) { outside++; return; }
    const est = isEst(t,f) || !detected.has(i);
    if (est && !showEst) { hidden++; return; }
    const between=est && stable && [f-1,f+1].every(g=>state.rawBoxes[g]?.some(b=>b[0]===i));
    onPitch.push({t,i,p,est,between});
  });
  const selected = onPitch.find(o=>o.i===state.selected);
  $("liveCalibrate").href = "calibrar.html?id="+encodeURIComponent(state.id)+"&frames="+f;
  $("livePosition").textContent = selected
    ? (showIdentity(selected.t,f)?liveLabel(selected.t,f):"Identidad sin verificar")+" · "+(stable?"Vista suavizada · ":"")+(selected.est ? "Interpolación" : "Proyección de los pies")+
      ` · X ${fmt(selected.p[0],1)} m · Y ${fmt(selected.p[1],1)} m desde la esquina superior izquierda.`
    : state.selected != null ? "Sin posición mostrable para este jugador en el fotograma."
    : "Campo "+PITCH.L+" × "+PITCH.W+" m · Selecciona un jugador para ver sus coordenadas.";
  $("pitchEmpty").textContent = hidden ? "Sin posiciones con detección directa" : "Sin posiciones disponibles en este fotograma";
  minimapHits = [];
  $("pitchEmpty").hidden = onPitch.length > 0;
  drawSpace(ctx, P, onPitch, f);
  if (state.toggles.shape) {
    for (const k of ["A", "B"]) {
      const pts = onPitch.filter((o) => visualKit(o.t,f) === k && o.t.role === "player" && (!o.est || o.between)).map((o) => P(...o.p));
      if (pts.length < 3) continue;
      const c = teamInfo(state.match, k).ui;
      ctx.fillStyle = hexA(c, 0.16); ctx.strokeStyle = hexA(c, 0.65); ctx.lineWidth = 1;
      ctx.beginPath(); hull(pts).forEach((q, j) => (j ? ctx.lineTo(...q) : ctx.moveTo(...q))); ctx.closePath(); ctx.fill(); ctx.stroke();
    }
  }
  const r = Math.max(3.5, w / 110);
  const fs = Math.max(8, w / 62);
  ctx.font = `600 ${fs}px "SF Mono", ui-monospace, monospace`;
  const kitOf = t => {
    const team=visualKit(t,f);
    return team==="A"||team==="B" ? (stable && d.meta.visual_kits?.[team]) || teamInfo(state.match,team).color : "#9ca3af";
  };
  const placed = [];
  // 1) puntos: color real de la equipación con un borde que contrasta con él (azul marino -> borde blanco)
  for (const { t, i, p, est, between } of onPitch) {
    const [x, y] = P(...p), sel = i === state.selected, kit = kitOf(t);
    const ring = inkOn(kit) === "#ffffff" ? "rgba(255,255,255,.9)" : "rgba(0,0,0,.7)";
    if (est && !between) {
      // posición estimada (tapado o fuera de plano): círculo hueco y discontinuo, sin relleno
      ctx.save(); ctx.globalAlpha = 0.8; ctx.setLineDash([3, 2]); ctx.strokeStyle = kit; ctx.lineWidth = 2;
      ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2); ctx.stroke(); ctx.restore();
    } else {
      ctx.fillStyle = kit; ctx.strokeStyle = ring; ctx.lineWidth = 1.5;
      if (t.role === "goalkeeper") { ctx.fillRect(x - r, y - r, 2 * r, 2 * r); ctx.strokeRect(x - r, y - r, 2 * r, 2 * r); }
      else { ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2); ctx.fill(); ctx.stroke(); }
    }
    if (sel) { ctx.strokeStyle = "#fff"; ctx.lineWidth = 2.5; ctx.beginPath(); ctx.arc(x, y, r * 2.2, 0, Math.PI * 2); ctx.stroke(); }
    placed.push([x - r, y - r, x + r, y + r]);
    minimapHits.push({ i, x, y });
  }
  // 2) etiquetas: la del seleccionado primero; se prueban arriba, abajo, derecha e izquierda del punto y se
  //    omite la que pisaría a otra (en una barrera de 6 jugadores no se lee nada si se dibujan todas)
  const labelled = onPitch.filter(({ i,t }) => showIdentity(t,f) && (state.toggles.labels || i === state.selected))
    .sort((a, b) => (b.i === state.selected) - (a.i === state.selected));
  const hit = (q) => placed.some((o) => q[0] < o[2] && q[2] > o[0] && q[1] < o[3] && q[3] > o[1]);
  ctx.textAlign = "left"; ctx.textBaseline = "top";
  for (const { t, i, p } of labelled) {
    const [x, y] = P(...p), txt = liveLabel(t,f), tw = ctx.measureText(txt).width, th = fs;
    const opts = [[x - tw / 2, y - r - th - 2], [x - tw / 2, y + r + 2], [x + r + 3, y - th / 2], [x - r - 3 - tw, y - th / 2]];
    for (let [lx, ly] of opts) {
      lx = Math.max(2, Math.min(w - tw - 2, lx)); ly = Math.max(1, Math.min(h - th - 1, ly));
      const box = [lx - 1, ly, lx + tw + 1, ly + th];
      if (hit(box) && i !== state.selected) continue;
      ctx.fillStyle = "rgba(0,0,0,.45)"; ctx.fillRect(box[0] - 1, box[1] - 1, box[2] - box[0] + 2, box[3] - box[1] + 2);
      ctx.fillStyle = "#fff"; ctx.fillText(txt, lx, ly);
      placed.push(box);
      break;
    }
  }
  const b = d.ball[f];
  if (state.toggles.ball && b && insidePitch([b[2],b[3]]) && (b[4] || showEst)) {
    const [x, y] = P(b[2], b[3]);
    ctx.fillStyle = "#fff"; ctx.strokeStyle = "#000"; ctx.lineWidth = 1;
    ctx.save();
    if (!b[4]) { ctx.strokeStyle = "#fff"; ctx.setLineDash([3,2]); }
    ctx.beginPath(); ctx.arc(x, y, r * 0.75, 0, Math.PI * 2);
    if (b[4]) ctx.fill();
    ctx.stroke(); ctx.restore();
  }
  const estimated = onPitch.filter(o=>o.est).length;
  $("onScreen").textContent = (onPitch.length-estimated)+" con detección · "+estimated+" estimadas"+
    (outside ? " · "+outside+" fuera" : "");
  const pi = d.possession[f];
  $("kOnBall").innerHTML = pi >= 0 && onPitch.some(o=>o.i===pi && showIdentity(o.t,f))
    ? `<span style="color:${colorOf(d.tracks[pi])}">${esc(state.unstable && !state.match?.players?.[d.tracks[pi].label] && d.tracks[pi].team ? teamName(d.tracks[pi].team) : liveLabel(d.tracks[pi],f))}</span>` : "—";
  const sh = d.shape[f] || {};
  $("kShapeA").textContent = sh.A ? `${fmt(sh.A[0])} × ${fmt(sh.A[1])} m` : "—";
  $("kShapeB").textContent = sh.B ? `${fmt(sh.B[0])} × ${fmt(sh.B[1])} m` : "—";
}

// ---------- línea de tiempo ----------
function drawTimeline() {
  const { ctx, w, h } = fitCanvas($("timelineCanvas"));
  const d = state.data;
  ctx.clearRect(0, 0, w, h);
  const pad = 8, X = (f) => pad + (f / (state.n - 1)) * (w - 2 * pad);
  const poss = d.possession;
  let start = 0;
  for (let f = 1; f <= state.n; f++) {
    const cur = poss[start] >= 0 ? d.tracks[poss[start]].team : null;
    const nxt = f < state.n && poss[f] >= 0 ? d.tracks[poss[f]].team : null;
    if (f === state.n || nxt !== cur) {
      if (cur) { ctx.fillStyle = teamInfo(state.match, cur).ui; ctx.fillRect(X(start), 6, Math.max(1, X(f) - X(start)), 12); }
      start = f;
    }
  }
  if (state.selected != null) {
    ctx.fillStyle = "rgba(255,255,255,.85)";
    let run = -1;
    for (let f = 0; f <= state.n; f++) {
      const on = f < state.n && (d.boxes[f] || []).some((b) => b[0] === state.selected);
      if (on && run < 0) run = f;
      if (!on && run >= 0) { ctx.fillRect(X(run), 22, Math.max(1, X(f) - X(run)), 3); run = -1; }
    }
  }
  for (const e of d.events) {
    ctx.fillStyle = e.type === "pass" ? "#9ca3af" : "#f87171";
    ctx.beginPath(); ctx.arc(X(e.frame), 33, 3, 0, Math.PI * 2); ctx.fill();
  }
  // tiros: línea fina del color del equipo; goles: línea alta con balón
  for (const sh of d.shots || []) {
    const x = X(sh.frame), goal = sh.outcome === "gol";
    ctx.fillStyle = teamInfo(state.match, sh.team).ui;
    ctx.fillRect(x - (goal ? 1.5 : 0.5), goal ? 2 : 4, goal ? 3 : 1, goal ? h - 16 : 18);
    if (goal) { ctx.beginPath(); ctx.arc(x, 6, 4.5, 0, Math.PI * 2); ctx.fillStyle = "#fff"; ctx.fill(); }
  }
  // momentos tácticos: rombos de color del equipo (fallos) o verdes (aciertos)
  const fbk = state.match.feedback || {};
  for (const m of d.moments || []) {
    if (fbk[m.id] === "ko") continue;
    const x = X(m.start), y = 42, r = m.id === state.mom.active ? 5 : 3.5;
    ctx.fillStyle = m.kind === "acierto" ? "#9fe870" : teamInfo(state.match, m.team).ui;
    ctx.beginPath(); ctx.moveTo(x, y - r); ctx.lineTo(x + r, y); ctx.lineTo(x, y + r); ctx.lineTo(x - r, y); ctx.closePath(); ctx.fill();
  }
  ctx.strokeStyle = "#2c3a34"; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(pad, h - 12.5); ctx.lineTo(w - pad, h - 12.5); ctx.stroke();
  ctx.fillStyle = "#6b7c74"; ctx.font = "10px 'SF Mono', ui-monospace, monospace"; ctx.textBaseline = "alphabetic";
  const secs = state.n / state.fps;
  const stepS = [5, 10, 30, 60, 300, 600].find((s) => secs / s <= 10) || 900;
  for (let s = 0; s <= secs; s += stepS) {
    ctx.textAlign = s === 0 ? "left" : s + stepS > secs ? "right" : "center";
    ctx.fillText(mmss(s), X(Math.min(s * state.fps, state.n - 1)), h - 1);
  }
  // partido en varios vídeos: dónde se unen, y la 2.ª parte con su nombre
  (d.meta.parts || []).slice(1).forEach((p, i) => {
    const px = X(p.frame), dos = p.half === 2 && d.meta.parts[i].half === 1;
    ctx.fillStyle = dos ? "#eafff4" : "#4d6158"; ctx.fillRect(px - .5, 0, 1, h - 14);
    if (dos) { ctx.textAlign = px > w - 60 ? "right" : "left"; ctx.fillText("2.ª parte", px + (px > w - 60 ? -4 : 4), h - 16); }
  });
  const x = X(state.frame), barra = $("timeline"), seg = Math.floor(state.frame / state.fps);
  if (barra.getAttribute("aria-valuenow") !== String(seg)) {
    barra.setAttribute("aria-valuenow", seg); barra.setAttribute("aria-valuemax", Math.floor(secs)); barra.setAttribute("aria-valuetext", `${mmss(seg)} / ${mmss(secs)}`);
  }
  ctx.fillStyle = "#fff"; ctx.fillRect(x - 1, 0, 2, h - 14);
  ctx.beginPath(); ctx.arc(x, 4, 4, 0, Math.PI * 2); ctx.fill();
}

// ---------- panel de jugador ----------
function drawPlayer() {
  const d = state.data, i = state.selected;
  $("playerEmpty").hidden = i != null; $("playerBody").hidden = i == null;
  $("legendSel").textContent = i != null ? `${nameOf(d.tracks[i])} en pantalla` : "jugador en pantalla";
  if (i == null) return;
  const t = d.tracks[i];
  const [fa, fb] = windowFrames();
  const st = playerStats(t, fa, fb);
  $("pDot").style.background = colorOf(t);
  const custom = state.match.players?.[t.label];
  const nombre = custom || nameOf(t);                     // el mismo nombre que en la lista; la etiqueta interna, detrás
  $("pName").innerHTML = nombre !== t.label ? `${esc(nombre)} <span class="real-label">${esc(t.label)}</span>` : esc(t.label);
  $("pTeam").textContent = t.role === "referee" ? "Árbitro" : `${teamName(t.team)}${t.role === "goalkeeper" ? " · portero" : ""}`;
  $("pRename").hidden = t.role === "referee" || !$("renameForm").hidden;
  $("pId").textContent = `track ${t.track_id}`;
  const cells = [
    ["Ahora", st && st.now != null ? fmt(st.now, 1) : "—", "km/h", true],
    ["Distancia", st ? fmt(st.dist) : "—", "m"],
    ["Por minuto", st && st.mpm != null ? fmt(st.mpm) : st ? `<span title="${MPM_WHY}">—</span>` : "—", "m"],
    ["Alta int.", st ? fmt(st.hiDist) : "—", "m"],
    ["Sprints", st ? fmt(st.sprints) : "—", ""],
    ["Vel. máxima", st && st.top != null ? fmt(st.top, 1) : "—", "km/h"],
    ["Toques", st ? fmt(st.touches) : "—", ""],
    ["Pases", st && st.attempts ? `${st.passes}/${st.attempts}` : "—", ""],
  ];
  const tag = betaTag("player", d.meta);
  $("pStats").innerHTML = cells.map(([l, v, u, live]) =>
    `<div class="stat"><div class="l">${l}${l === "Toques" ? "" : tag}</div><div class="v${live ? " live" : ""}">${v}${v !== "—" && !v.endsWith("—</span>") && u ? `<small>${u}</small>` : ""}</div></div>`).join("");
  const th = d.thresholds;
  $("speedNote").textContent = `· ${fmt(st ? st.secs / 60 : 0, 1)} min rastreado · discontinua: alta int. ${fmt(th.high_intensity_kmh, 1)}, sprint ${fmt(th.sprint_kmh, 1)} km/h`;
  drawSpeedChart(t);
  drawHeatmap(t, fa, fb);
}

function drawSpeedChart(t) {
  const { ctx, w, h } = fitCanvas($("speedChart"));
  ctx.clearRect(0, 0, w, h);
  const padL = 26, padB = 16, padT = 6, ymax = 35;
  const X = (f) => padL + (f / (state.n - 1)) * (w - padL - 6);
  const Y = (v) => padT + (1 - Math.min(v, ymax) / ymax) * (h - padT - padB);
  ctx.font = "9px 'SF Mono', ui-monospace, monospace"; ctx.fillStyle = "#6b7c74"; ctx.strokeStyle = "#1f2a26"; ctx.lineWidth = 1;
  for (const v of [0, 10, 20, 30]) {
    ctx.beginPath(); ctx.moveTo(padL, Y(v) + 0.5); ctx.lineTo(w - 6, Y(v) + 0.5); ctx.stroke();
    ctx.textAlign = "right"; ctx.textBaseline = "middle"; ctx.fillText(v, padL - 5, Y(v));
  }
  ctx.textAlign = "center"; ctx.textBaseline = "alphabetic";
  const secs = state.n / state.fps, stepS = [5, 10, 30, 60, 300, 600].find((s) => secs / s <= 8) || 900;
  for (let s = stepS; s < secs; s += stepS) ctx.fillText(mmss(s), X(s * state.fps), h - 2);
  ctx.setLineDash([4, 4]); ctx.strokeStyle = "#a16207";
  for (const v of [state.data.thresholds.high_intensity_kmh, state.data.thresholds.sprint_kmh]) {
    ctx.beginPath(); ctx.moveTo(padL, Y(v)); ctx.lineTo(w - 6, Y(v)); ctx.stroke();
  }
  ctx.setLineDash([]);
  const [fa, fb] = windowFrames(), end = Math.min(fb, t.f0 + t.v.length - 1);       // el mismo tramo que las cifras de encima
  const segs = []; let cur = [];
  for (let f = Math.max(fa, t.f0); f <= end; f++) {
    const v = t.v[f - t.f0];
    if (v != null) cur.push([X(f), Y(v)]); else if (cur.length) { segs.push(cur); cur = []; }
  }
  if (cur.length) segs.push(cur);
  const col = colorOf(t);
  for (const sg of segs) {
    if (sg.length < 2) continue;
    const grad = ctx.createLinearGradient(0, padT, 0, h - padB);
    grad.addColorStop(0, hexA(col, 0.4)); grad.addColorStop(1, hexA(col, 0.03));
    ctx.fillStyle = grad;
    ctx.beginPath(); ctx.moveTo(sg[0][0], Y(0)); sg.forEach((p) => ctx.lineTo(...p)); ctx.lineTo(sg.at(-1)[0], Y(0)); ctx.fill();
    ctx.strokeStyle = col; ctx.lineWidth = 1.5;
    ctx.beginPath(); sg.forEach((p, k) => (k ? ctx.lineTo(...p) : ctx.moveTo(...p))); ctx.stroke();
  }
  ctx.fillStyle = "#fff"; ctx.fillRect(X(state.frame) - 0.5, padT, 1.5, h - padT - padB);
}

function drawHeatmap(t, fa, fb) {
  const { ctx, w, h } = fitCanvas($("heatmap"));
  ctx.clearRect(0, 0, w, h);
  const pw = Math.min(w, h * PITCH.L / PITCH.W), ph = pw * PITCH.W / PITCH.L;
  const x0 = (w - pw) / 2, y0 = (h - ph) / 2;
  const P = drawPitch(ctx, x0, y0, pw, ph, { dim: true });
  ctx.save(); ctx.beginPath(); ctx.rect(x0, y0, pw, ph); ctx.clip();
  ctx.globalCompositeOperation = "lighter";
  const rad = pw / 14, step = Math.max(2, Math.round((fb - fa) / 1500));
  let n = 0;
  for (let f = Math.max(fa, t.f0); f <= fb; f += step) {
    const p = posAt(t, f); if (!p) continue; n++;
    const [x, y] = P(...p);
    const g = ctx.createRadialGradient(x, y, 0, x, y, rad);
    g.addColorStop(0, `rgba(255,120,30,${Math.min(0.25, 0.1 * step / 2)})`); g.addColorStop(1, "rgba(255,60,0,0)");
    ctx.fillStyle = g; ctx.fillRect(x - rad, y - rad, 2 * rad, 2 * rad);
  }
  ctx.restore();
  const p = posAt(t, state.frame);
  if (p) {
    const [x, y] = P(...p);
    ctx.strokeStyle = "#fff"; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(x, y, 5, 0, Math.PI * 2); ctx.stroke();
  }
  $("heatNote").textContent = `· ${mmss(fa / state.fps)}–${mmss(fb / state.fps)} · ${fmt((n * step) / state.fps)} s en campo`;
}

// ---------- pestañas ----------
function teamTotals(team, fa, fb) {
  const d = state.data;
  let dist = 0, hi = 0, spr = 0, secs = 0, vsecs = 0, tracked = 0;
  for (const t of d.tracks.filter((t) => t.team === team && t.role !== "referee")) {
    const s = playerStats(t, fa, fb); if (!s) continue;
    dist += s.dist; hi += s.hiDist; spr += s.sprints; secs += s.secs; vsecs += s.vsecs;
  }
  // jugadores a la vista de media en los fotogramas del intervalo con datos (no en primeros planos ni repeticiones)
  let dataFr = 0;
  for (let f = Math.max(0, fa); f <= fb; f++) { const s = d.shape[f]; if (s && (s.A || s.B)) dataFr++; }
  tracked = dataFr ? secs / (dataFr / state.fps) : 0;
  const ev = d.events.filter((e) => e.frame >= fa && e.frame <= fb && e.team === team);
  const shapes = d.shape.slice(fa, fb + 1).map((s) => s[team]).filter(Boolean);
  const avg = (k) => (shapes.length ? shapes.reduce((a, s) => a + s[k], 0) / shapes.length : null);
  return { dist, hi, spr, ...teamPace(dist, hi, spr, vsecs),   // por jugador y 90' medidos (common.js)
    passes: ev.filter((e) => e.type === "pass").length,
    turn: ev.filter((e) => e.type === "turnover").length, ...formaConBase(avg(0), avg(1), shapes.length / Math.max(1, fb - fa + 1)), tracked,
    shapeShare: shapes.length / Math.max(1, fb - fa + 1) };
}

// ---------- comparar dos tramos (Resumen): «¿funcionó el cambio del descanso?» ----------
// Mismas cuentas que el resumen (teamTotals, possessionStats) en dos ventanas elegidas en minutos.
// Solo calcula al abrir el desplegable o cambiar un minuto: en un partido de 90' no frena el vídeo.
function setupTramos() {
  const box = $("tramosBox"); if (!box) return;
  const min = Math.max(1, Math.round(state.n / state.fps / 60)), mid = Math.round(min / 2);
  [["t1a", 0], ["t1b", mid], ["t2a", mid], ["t2b", min]].forEach(([id, v]) => { $(id).value = v; $(id).max = min; });
  const our = state.match?.our; if (our === "A" || our === "B") $("tramosTeam").value = our;
  const go = () => { if (box.open) drawTramos(); };
  box.addEventListener("toggle", go);
  ["tramosTeam", "t1a", "t1b", "t2a", "t2b"].forEach((id) => $(id).addEventListener("input", go));
}

function tramoStats(k, ma, mb) {
  const fps = state.fps, fa = Math.max(0, Math.round(Math.min(ma, mb) * 60 * fps)), fb = Math.min(state.n - 1, Math.round(Math.max(ma, mb) * 60 * fps) - 1);
  if (!(fb > fa)) return null;
  const t = teamTotals(k, fa, fb), ps = possessionStats(fa, fb), parte = ps.assigned / ps.frames;
  return { fa, fb, poss: ps.pct == null ? null : (k === "A" ? ps.pct : 100 - ps.pct), parte,
    passes: passCount(t.passes, parte), turn: passCount(t.turn, parte), width: t.width, depth: t.depth, mpm: t.mpm, vista: t.shapeShare };
}

function drawTramos() {
  const k = $("tramosTeam").value, num = (id) => Number($(id).value) || 0;
  const a = tramoStats(k, num("t1a"), num("t1b")), b = tramoStats(k, num("t2a"), num("t2b"));
  const cell = (v, d, u = "") => (v == null || !Number.isFinite(v) ? "—" : `${fmt(v, d)}${u}`);
  const diff = (x, y, d, u = "") => (x == null || y == null || !Number.isFinite(x) || !Number.isFinite(y) ? "—" : `${y - x > 0 ? "+" : ""}${fmt(y - x, d)}${u}`);
  $("t1h").textContent = a ? `${mmss(Math.round(a.fa / state.fps))}–${mmss(Math.round((a.fb + 1) / state.fps))}` : "Tramo 1";
  $("t2h").textContent = b ? `${mmss(Math.round(b.fa / state.fps))}–${mmss(Math.round((b.fb + 1) / state.fps))}` : "Tramo 2";
  const rows = [["Posesión", "poss", 0, " %"], ["Pases", "passes", 0, ""], ["Pérdidas", "turn", 0, ""], ["Anchura", "width", 1, " m"],
    ["Profundidad", "depth", 1, " m"], ["Media m/min", "mpm", 0, ""], ["Tiempo con dueño del balón", "parte", 0, " %", 100], ["Tiempo con la forma medida", "vista", 0, " %", 100]];
  $("tramosRows").innerHTML = rows.map(([name, key, d, u, mul = 1]) => {
    const r = (v) => (v == null || !Number.isFinite(v) ? null : Math.round(v * mul * 10 ** d) / 10 ** d);   // la resta cuadra con lo que se ve
    const x = r(a?.[key]), y = r(b?.[key]);
    return `<tr><td>${name}</td><td class="mono">${cell(x, d, u)}</td><td class="mono">${cell(y, d, u)}</td><td class="mono">${diff(x, y, d, u)}</td></tr>`;
  }).join("");
  const notas = [], tt = window.t || String;   // cada frase por separado: así se traducen
  if (!a || !b) notas.push(tt("Elige en cada tramo un minuto de inicio menor que el de fin."));
  else {
    const lo = Math.min(a.parte, b.parte), hi = Math.max(a.parte, b.parte);
    if (hi > 0 && lo < hi / 2) notas.push(tt(`Un tramo tiene mucha menos información de quién lleva el balón (${fmt(100 * lo)} % frente a ${fmt(100 * hi)} %): compara con cuidado.`));
    notas.push(tt("La diferencia no prueba que la causa sea el cambio: revisa las jugadas en el vídeo."));
  }
  $("tramosNote").textContent = notas.join(" ");
}

function possessionStats(fa, fb) {
  fa = Math.ceil(fa);
  const d = state.data; let pa = 0, pb = 0;
  for (let f = fa; f <= fb; f++) {
    const i = d.possession[f]; if (i < 0) continue;
    if (d.tracks[i].team === "A") pa++; else if (d.tracks[i].team === "B") pb++;
  }
  const tot = pa + pb;
  return { pct: possShown(tot / (fb - fa + 1), teamsDoubtful(d.meta, state.match)) ? (100 * pa) / tot : null, assigned: tot, frames: fb - fa + 1 };
}

/** Mapa de dominio por zonas (common.js: pintarZonas) del tramo elegido arriba o de 15 en 15 minutos. */
function drawZonas(clave, esp) {
  const sel = $("zonasTramo"), ts = state.tramos15 ||= tramos15(state.n, state.fps);
  if (ts.length && !sel.options.length) {
    sel.innerHTML = `<option value="">Tramo elegido arriba</option>` + ts.map((x, i) => `<option value="${i}">${x.txt}</option>`).join("");
    sel.hidden = false;
    sel.onchange = () => drawOverview();
  }
  const x = sel.value === "" ? null : ts[+sel.value], id = (x ? `t${sel.value}` : clave) + JSON.stringify(state.match.teams || {});
  if (state.zonas?.id === id) return;
  const e = x ? spaceRow(state.data, state.match, x.fa, x.fb) : esp, hay = !!e?.zonas.some(Boolean);
  state.zonas = { id, e, turno: {} };
  $("zonasBox").hidden = !hay && !(ts.length && !teamsDoubtful(state.data.meta, state.match));
  $("zonasMapa").hidden = !hay;
  $("zonasPie").textContent = hay ? "" : "En este tramo no hay datos suficientes para el mapa.";
  if (!hay) return;
  pintarZonas($("zonasMapa"), e.zonas, state.match);
  $("zonasMapa").querySelectorAll("button.zona").forEach((b) => (b.onclick = () => {
    const i = +b.dataset.z, z = e.zonas[i], fs = zonaDe(z).k === "A" ? z.masA : z.masB, n = (state.zonas.turno[i] ?? -1) + 1;
    state.zonas.turno[i] = n;
    const f = fs[n % fs.length];                          // cada pulsación, el siguiente momento
    seekFrame(Math.round(f - 2 * state.fps)); video.play().catch(() => {});
    $("zonasPie").textContent = `Momento ${(n % fs.length) + 1} de ${fs.length}, en ${mmss(f / state.fps)}.`;
  }));
}

function drawOverview() {
  const [fa, fb] = windowFrames();
  const { pct: A, assigned, frames } = possessionStats(fa, fb);
  const doubtful = teamsDoubtful(state.data.meta, state.match);
  $("possA").parentElement.style.display = A != null ? "" : "none";
  $("possCoverage").textContent = assigned
    ? `Reparto calculado sobre ${mmss(assigned / state.fps)} de ${mmss(frames / state.fps)} del tramo (${fmt(100 * assigned / frames, 1)} %). El tiempo sin equipo asignado queda fuera del cálculo.`
    : "No se pudo asignar la posesión a ningún equipo en este tramo. Revisa la jugada en el vídeo.";
  if (doubtful) {
    $("possCoverage").innerHTML = `No se enseña el reparto: las equipaciones se distinguen mal en este vídeo. <a href="equipos.html?id=${encodeURIComponent(state.id)}">Revisa los equipos</a> y confírmalos para verlo.`;
  } else if (assigned && A == null) {
    $("possCoverage").textContent = `No se enseña el reparto: solo se sabe quién tiene el balón ${mmss(assigned / state.fps)} de ${mmss(frames / state.fps)} (${fmt(100 * assigned / frames, 1)} %), y hace falta el 10 %.`;
  } else if (assigned && assigned < frames/2) {
    $("possCoverage").textContent += " Hay datos de menos de la mitad del tramo. Evita extrapolar el reparto.";
  }
  const panel = $("pendingPossession");
  const pending = (state.data.summary?.meta?.pending_events ?? state.data.meta.pending_events ?? [])
    .filter(e=>e.frame>=fa && e.frame<=fb);
  panel.hidden = !pending.length;
  panel.querySelector("summary").textContent = `Jugadas fuera del recuento · ${pending.length}`;
  const reasons = {salto:"salto de posición",sin_balon:"balón sin localizar",disputa:"disputa"};
  panel.querySelector("div").replaceChildren(...pending.map(e=>{
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = mmss(e.frame/state.fps)+" · "+(e.type==="pass"?"Pase":"Pérdida")+" · "+reasons[e.reason];
    button.onclick = ()=>{
      seekFrame(Math.round((e.release_s-1)*state.fps));
      video.play().catch(()=>{});
    };
    return button;
  }));
  const a = A ?? 50;
  $("possA").style.width = `${a}%`; $("possB").style.width = `${100 - a}%`;
  $("possA").textContent = A != null && a >= 8 ? `${fmt(a)} %` : "";
  $("possB").textContent = A != null && 100 - a >= 8 ? `${fmt(100 - a)} %` : "";
  $("possALabel").textContent = A != null ? `${teamName("A")} ${fmt(a)} %` : "Sin posesión estimada aún";
  $("possBLabel").textContent = A != null ? `${fmt(100 - a)} % ${teamName("B")}` : "";
  const ta = teamTotals("A", fa, fb), tb = teamTotals("B", fa, fb);
  const sh = (state.data.shots || []).filter((x) => x.frame >= fa && x.frame <= fb);
  if ($("goalSrcNote")) $("goalSrcNote").textContent = state.data.meta?.scoreboard?.score?.length
    ? "; con marcador en pantalla, los goles salen del marcador (equipo y momento)" : "";
  const shc = (k, f) => sh.filter((x) => x.team === k && f(x)).length;
  // goles: los del resultado introducido si se mira el partido entero y no hay marcador en el vídeo
  const full = fa <= 0 && fb >= state.n - 1, res = !state.data.meta?.scoreboard?.score?.length && state.match.result;
  const parte = assigned / frames;                       // tiempo con dueño conocido: de ahí salen pases y pérdidas
  // «0 tiros» sin haber visto el balón sería falso; si se vio alguno, o hay marcador en pantalla, se cuenta
  const tiros = (k, f) => shc(k, f) || (state.data.meta?.scoreboard?.score?.length ? 0 : passCount(0, parte));
  const rows = [
    ["Goles", full && res ? res.A : tiros("A", (x) => x.outcome === "gol"), full && res ? res.B : tiros("B", (x) => x.outcome === "gol"), 0, ""],
    ["Tiros", tiros("A", (x) => !x.approx), tiros("B", (x) => !x.approx), 0, ""],
    ["A puerta", tiros("A", (x) => !x.approx && x.outcome !== "fuera"), tiros("B", (x) => !x.approx && x.outcome !== "fuera"), 0, ""],
    ["Media m/min", ta.mpm, tb.mpm, 0, ""],
    ["Alta int. / jugador 90'", ta.hi90, tb.hi90, 0, " m"], ["Sprints / jugador 90'", ta.spr90, tb.spr90, 1, ""],
    ["Distancia medida", teamKm(ta), teamKm(tb), 2, " km"],
    ["Pases", passCount(ta.passes, parte), passCount(tb.passes, parte), 0, ""], ["Pérdidas", passCount(ta.turn, parte), passCount(tb.turn, parte), 0, ""],
    ["Anchura", ta.width, tb.width, 1, " m"], ["Profundidad", ta.depth, tb.depth, 1, " m"],
    ["A la vista (media, con datos)", ta.tracked, tb.tracked, 1, ""],
  ];
  const clave = `${fa}-${fb}`, esp = state.espacio?.clave === clave ? state.espacio.v : spaceRow(state.data, state.match, fa, fb);
  state.espacio = { clave, v: esp };
  if (esp) rows.push(["Espacio", esp.A, esp.B, 0, " %"]);
  $("spaceNote").hidden = !esp; $("spaceNote").textContent = esp?.note || "";
  drawZonas(clave, esp);
  // como en el informe: la forma sale solo de los fotogramas con ≥ 3 jugadores de campo a la vista
  const forma = ta.width != null || tb.width != null;
  $("shapeNote").hidden = !forma;
  $("shapeNote").textContent = forma ? shapeNote(teamName("A"), ta.shapeShare, teamName("B"), tb.shapeShare) : "";
  // ritmo vacío: por qué (common.js: paceWhyNote)
  const ritmo = [["A", ta], ["B", tb]].filter(([, x]) => x.paceWhy).map(([k, x]) => `${teamName(k)}: ${(window.t || String)(paceWhyNote(x.paceWhy))}`);   // el nombre no se traduce
  $("paceNote").hidden = !ritmo.length;
  $("paceNote").textContent = ritmo.length ? `${(window.t || String)("Sin metros por minuto, alta intensidad ni sprints.")} ${ritmo.join(" · ")}.` : "";   // cada pieza traducida: el conjunto no está en el diccionario
  // estilo de juego (partido completo): solo con datos de posición, no con pases/pérdidas aún ruidosos
  const TS = state.data.team_style || {}, RL = state.data.roles || {};
  const whole = fa <= 1 && fb >= (state.data.meta?.frames || 0) - 2;
  const reparto = possessionShare(state.data.possession, state.data.tracks), duda = teamsDoubtful(state.data.meta, state.match);
  $("styleNote").hidden = !(whole && TS.A && TS.B);
  $("styleNote").textContent = styleNote(reparto, duda);
  if (whole && TS.A && TS.B && styleShown(reparto, duda)) {
    rows.push(["Dominio territorial", TS.A.field_tilt_pct, TS.B.field_tilt_pct, 0, " %"],
      ["Entradas últ. tercio", TS.A.final_third_entries, TS.B.final_third_entries, 0, ""],
      ["Entradas al área", TS.A.box_entries, TS.B.box_entries, 0, ""],
      ["Presión (<3 m)", TS.A.press_share_pct, TS.B.press_share_pct, 0, " %"]);
    const PA = TS.A.passing, PB = TS.B.passing;
    if (PA && PB) rows.push(["Pases progresivos", PA.progressive, PB.progressive, 0, ""],
      ["Pases al últ. tercio", PA.into_final_third, PB.into_final_third, 0, ""],
      ["Pases al área", PA.into_box, PB.into_box, 0, ""],
      ["Pases hacia delante", PA.forward_pct, PB.forward_pct, 0, " %"],
      ["Longitud media pase", PA.mean_length_m, PB.mean_length_m, 1, " m"]);
  }
  if (whole && RL.A?.available && RL.B?.available) {
    rows.push(["Altura defensa", RL.A.defensive_line_m, RL.B.defensive_line_m, 0, " m"],
      ["Largo bloque", RL.A.block_length_m, RL.B.block_length_m, 0, " m"]);
  }
  $("compare").innerHTML = rows.map(([n, va, vb, dd, u]) => {
    const m = Math.max(va || 0, vb || 0) || 1;
    return `<div class="va">${fmt(va, dd)}${va != null ? u : ""}</div>
      <div class="bar l"><i style="width:${(100 * (va || 0)) / m}%"></i></div>
      <div class="name">${n}</div>
      <div class="bar r"><i style="width:${(100 * (vb || 0)) / m}%"></i></div>
      <div class="vb">${fmt(vb, dd)}${vb != null ? u : ""}</div>`;
  }).join("");
}

// abreviaturas habituales en español (únicas dentro de un dibujo)
const ROLE_ABBR = { "Lateral izquierdo": "LI", "Lateral derecho": "LD", "Central": "DFC", "Central izquierdo": "DFCI",
  "Central derecho": "DFCD", "Carrilero izquierdo": "CRI", "Carrilero derecho": "CRD", "Pivote izquierdo": "PIVI",
  "Pivote derecho": "PIVD", "Mediocentro defensivo": "MCD", "Mediocentro": "MC", "Mediocentro izquierdo": "MCI",
  "Mediocentro derecho": "MCDE", "Interior izquierdo": "INI", "Interior derecho": "IND", "Medio izquierdo": "MI",
  "Medio derecho": "MD", "Mediapunta": "MP", "Mediapunta izquierdo": "MPI", "Mediapunta derecho": "MPD",
  "Extremo izquierdo": "EI", "Extremo derecho": "ED", "Delantero centro": "DC", "Delantero izquierdo": "DCI",
  "Delantero derecho": "DCD" };
const roleAbbr = (n) => ROLE_ABBR[n] || n.split(" ").map((w) => w[0]).join("").slice(0, 3).toUpperCase();

// minigráfica de la intensidad por tramos de 15 min (huecos donde no hay datos suficientes)
function spark(v) {
  const vals = (v || []).map((x) => (x == null ? null : +x));
  const ok = vals.filter((x) => x != null);
  if (ok.length < 2) return "—";
  const lo = Math.min(...ok) * 0.95, hi = Math.max(...ok) * 1.05, W = 56, H = 16, dx = W / Math.max(1, vals.length - 1);
  let d = "", pen = false;
  vals.forEach((x, i) => {
    if (x == null) { pen = false; return; }
    const y = H - ((x - lo) / Math.max(1e-6, hi - lo)) * H;
    d += `${pen ? "L" : "M"}${(i * dx).toFixed(1)},${y.toFixed(1)}`; pen = true;
  });
  return `<svg class="spark" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" aria-label="${ok.map((x) => fmt(x)).join(", ")} m/min"><path d="${d}" fill="none" stroke="currentColor" stroke-width="1.5"/></svg>`;
}

// nombre del jugador del puesto: el que puso el entrenador o, si no, el de la alineación de la retransmisión
const roleNameOf = (k, role) => state.match?.role_names?.[k]?.[role] || state.data?.roles?.[k]?.lineup_names?.[role] || "";

// Dibujo y puestos: datos por puesto (fiables aunque las identidades se rompan) y dibujo con y sin balón
function drawRoles() {
  const box = $("rolesBox"), R = state.data?.roles || {};
  const teams = ["A", "B"].filter((k) => R[k]?.available);
  box.hidden = !teams.length;
  if (!teams.length) return;
  const n = (v, d = 0) => (v == null || Number.isNaN(v) ? "—" : fmt(v, d));
  box.innerHTML = `<h3 class="roles-title">Dibujo y puestos</h3>
    <p class="small muted">Cada jugador de campo ocupa en cada instante un puesto según su posición respecto a sus compañeros.
    Así hay datos por puesto aunque no se sepa quién es cada jugador. Solo cuentan los instantes con el equipo casi completo a la vista.</p>
    <div class="roles-grid">${teams.map((k) => {
      const r = R[k];
      const rows = [...r.roles].sort((a, b) => b.rel[0] - a.rel[0] || b.rel[1] - a.rel[1]);
      // evolución por tramos de 15 min: solo si algún puesto tiene al menos dos tramos con datos
      const evo = rows.some((x) => (x.m_per_min_by_15 || []).filter((v) => v != null).length >= 2);
      return `<div class="roles-team">
        <div class="roles-head"><span class="team-dot" style="background:${teamColor(k)}"></span><b>${esc(teamName(k))}</b>
          <span class="roles-form" ${r.formation_alt ? `title="Las posiciones medias encajan casi igual de bien con un ${esc(r.formation_alt)}"` : ""}>${esc(r.formation)}${r.formation_alt ? ` <small class="muted">o ${esc(r.formation_alt)}</small>` : ""}</span></div>
        <div class="small muted roles-sub">Con balón ${esc(r.formation_in_possession || "—")} · sin balón ${esc(r.formation_out_of_possession || "—")}
          · defensa a ${n(r.defensive_line_m)} m de su portería · bloque ${n(r.block_length_m)} × ${n(r.block_width_m)} m
          ${r.lineup_names ? `<br>${r.lineup_source === "ESPN" ? "Nombres de la alineación oficial (ESPN) emparejados por puesto: orientativos; en el vídeo, los confirmados por dorsal van sin «?»" : "Nombres de la alineación que enseñó la retransmisión, por posición en su dibujo"}${r.lineup_gk ? ` · portero ${esc(r.lineup_gk)}` : ""}. Se pueden cambiar.` : ""}</div>
        <canvas class="roles-pitch" data-team="${k}" width="340" height="230" aria-label="Posición media de cada puesto"></canvas>
        <div class="roles-scroll"><table class="table roles-table"><thead><tr><th>Puesto</th><th>Min.</th><th>Dist. (m)</th><th>m/min</th><th title="Metros por minuto con balón de su equipo · con balón del rival">Con · sin</th>${evo ? '<th title="Metros por minuto en tramos de 15 min">Evolución</th>' : ""}<th>Alta int.</th><th>Sprints</th><th>Punta</th></tr></thead>
        <tbody>${rows.map((x) => `<tr class="role-row ${state.roleHeat?.[k] === x.name ? "sel" : ""}" data-team="${k}" data-role="${esc(x.name)}" title="Clic: mapa de calor del puesto"><td><span class="mono small muted">${esc(roleAbbr(x.name))}</span> ${esc(x.name)}
          <button class="role-name" type="button" data-team="${k}" data-role="${esc(x.name)}" title="Poner el nombre del jugador que ocupó este puesto">${esc(roleNameOf(k, x.name) || "+ nombre")}</button></td><td>${n(x.minutes, 0)}</td><td>${n(x.distance_m)}</td><td>${n(x.m_per_min)}</td><td class="small">${n(x.m_per_min_in)} · ${n(x.m_per_min_out)}</td>
          ${evo ? `<td>${spark(x.m_per_min_by_15)}</td>` : ""}<td>${n(x.high_intensity_m)}</td><td>${n(x.sprints)}</td><td>${n(x.top_speed_kmh, 1)}</td></tr>`).join("")}</tbody></table></div>
      </div>`;
    }).join("")}</div>`;
  box.querySelectorAll(".role-name").forEach((b) => (b.onclick = async () => {
    const k = b.dataset.team, role = b.dataset.role;
    const v = prompt(`Jugador que ocupó «${role}» (${teamName(k)}). Déjalo vacío para quitarlo` +
      (state.data?.roles?.[k]?.lineup_names?.[role] ? " (volverá el de la alineación de la retransmisión)." : "."), roleNameOf(k, role));
    if (v == null) return;
    const rn = JSON.parse(JSON.stringify(state.match.role_names || {}));
    rn[k] = rn[k] || {};
    if (v.trim()) rn[k][role] = v.trim().slice(0, 40); else delete rn[k][role];
    try { await saveMatch({ role_names: rn }); drawRoles(); toast("Puesto guardado"); }
    catch (e) { toast(`No se pudo guardar: ${e.message}`); }
  }));
  box.querySelectorAll(".role-row").forEach((tr) => (tr.onclick = (e) => {
    if (e.target.closest(".role-name")) return;
    state.roleHeat = state.roleHeat || {};
    const k = tr.dataset.team, role = tr.dataset.role;
    state.roleHeat[k] = state.roleHeat[k] === role ? null : role;
    drawRoles();
  }));
  box.querySelectorAll(".roles-pitch").forEach((cv) => {
    const k = cv.dataset.team, r = R[k], ctx = cv.getContext("2d");
    const W = cv.width, H = cv.height;
    ctx.clearRect(0, 0, W, H);
    drawPitch(ctx, 4, 4, W - 8, H - 8);
    // posiciones relativas al centro del equipo, atacando hacia la derecha; se sitúan alrededor del centro del campo
    const sx = (W - 8) / PITCH.L, sy = (H - 8) / PITCH.W;
    const sel = state.roleHeat?.[k] && r.roles.find((x) => x.name === state.roleHeat[k]);
    if (sel?.heat?.length) {                                  // mapa de calor del puesto elegido (atacando a la derecha)
      const nx = sel.heat.length, ny = sel.heat[0].length, mx = Math.max(1, ...sel.heat.flat());
      for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) {
        const v = sel.heat[i][j] / mx; if (v <= 0.02) continue;
        ctx.fillStyle = `rgba(255,${Math.round(220 - 180 * v)},40,${0.15 + 0.6 * v})`;
        ctx.fillRect(4 + (i * PITCH.L / nx) * sx, 4 + ((ny - 1 - j) * PITCH.W / ny) * sy, (PITCH.L / nx) * sx + 0.5, (PITCH.W / ny) * sy + 0.5);
      }
    }
    ctx.font = "600 10px system-ui, sans-serif"; ctx.textAlign = "center";
    for (const x of r.roles) {
      if (sel && x.name !== sel.name) ctx.globalAlpha = 0.35; else ctx.globalAlpha = 1;
      const px = 4 + (PITCH.L / 2 + x.rel[0] * 1.6) * sx, py = 4 + (PITCH.W / 2 - x.rel[1]) * sy;
      // con nombre de jugador que empieza por dorsal ("11 Salah"), el círculo lleva el dorsal
      const num = (roleNameOf(k, x.name).match(/^(\d{1,2})\b/) || [])[1];
      const ab = num || roleAbbr(x.name), rad = Math.max(9, ctx.measureText(ab).width / 2 + 4);
      ctx.fillStyle = teamColor(k); ctx.beginPath(); ctx.arc(px, py, rad, 0, Math.PI * 2); ctx.fill();
      ctx.strokeStyle = "rgba(0,0,0,.55)"; ctx.lineWidth = 1; ctx.stroke();
      ctx.fillStyle = inkOn(teamColor(k)); ctx.fillText(ab, px, py + 3.5);
    }
    ctx.globalAlpha = 1;
  });
}

function drawPlayersTable() {
  drawRosterInfo();
  drawRoles();
  const d = state.data;
  const [fa, fb] = windowFrames();
  const minFrames = state.unstable ? Math.round(state.fps * 120) : 0;
  let note = $("playersNote");
  if (!note) {
    note = document.createElement("p"); note.id = "playersNote"; note.className = "small muted";
    $("playersTable").before(note);
  }
  note.hidden = !state.unstable;
  note.textContent = state.unstable
    ? "Con esta cámara los jugadores salen y entran de plano. Se unen sus tramos cuando es seguro, pero un mismo jugador aún puede aparecer en varias filas: se muestran los seguidos 2 minutos o más. Las cifras de equipo (Resumen) cuentan a todos."
    : "";
  // un mismo jugador en varios tramos: si su dorsal se confirmó (o el entrenador le puso nombre), una sola fila
  const idOf = (t) => {
    if (state.match?.players?.[t.label]) return `${t.team}|${state.match.players[t.label]}`;
    const name=nombreGlobal(t);
    return name && t.pseg?.some(sg=>sg[3]) ? `${t.team}|${name}` : null;
  };
  const groups = new Map(), rows = [];
  d.tracks.forEach((t, i) => {
    const id = idOf(t);
    if (id) { if (!groups.has(id)) groups.set(id, []); groups.get(id).push([t, i]); }
    else if ((t.x?.length || 0) >= minFrames) {
      const s = playerStats(t, fa, fb);
      rows.push({ i, t, label: nameOf(t), secs: s?.secs || 0, distance: s ? s.dist : -1, mpm: s?.mpm ?? -1, hi: s ? s.hiDist : -1,
        top: s?.top ?? -1, passes: s ? s.passes : -1, attempts: s ? s.attempts : 0, s });
    }
  });
  for (const [id, list] of groups) {
    let secs = 0, dist = 0, hi = 0, top = -1, vsecs = 0, passes = 0, attempts = 0, any = null, best = list[0];
    for (const [t, i] of list) {
      const s = playerStats(t, fa, fb);
      if ((t.x?.length || 0) > (best[0].x?.length || 0)) best = [t, i];
      if (!s) continue;
      any = s; secs += s.secs || 0; dist += s.dist; hi += s.hiDist; top = Math.max(top, s.top ?? -1); vsecs += s.vsecs || 0;
      passes += s.passes || 0; attempts += s.attempts || 0;
    }
    const name = id.split("|").slice(1).join("|");
    rows.push({ i: best[1], t: best[0], secs, label: list.length > 1 ? `${name} (${list.length} tramos)` : name,
      distance: any ? dist : -1, mpm: any && vsecs >= MIN_PLAYER_SPEED_S ? dist / vsecs * 60 : -1, hi: any ? hi : -1,
      top, passes: any ? passes : -1, attempts, s: any });
  }
  const { key, dir } = state.sort;
  rows.sort((x, y) => (key === "label" ? x.label.localeCompare(y.label, "es", { numeric: true }) : x[key] - y[key]) * dir);
  $("playersTable").querySelector("tbody").innerHTML = rows.map((r) => `
    <tr data-i="${r.i}" tabindex="0" data-pulsa aria-selected="${r.i === state.selected}" class="${r.i === state.selected ? "sel" : ""} ${r.s ? "" : "off"}">
      <td><span class="team-dot" style="display:inline-block;margin-right:6px;background:${colorOf(r.t)}"></span>${esc(r.label)}${pistaEnRevision(r.t,state.match?.players)?' <span class="small muted">· Identidad por revisar</span>':""}${r.s && r.secs ? `<span class="small muted" title="Tiempo con posición medida: las cifras de la fila cuentan solo ese tiempo"> · ${Math.max(1, Math.round(r.secs / 60))} min medidos</span>` : ""}</td>
      <td>${r.s ? fmt(r.distance) : "—"}</td><td>${r.s && r.mpm >= 0 ? fmt(r.mpm) : r.s ? `<span title="${MPM_WHY}">—</span>` : "—"}</td>
      <td>${r.s ? fmt(r.hi) : "—"}</td><td>${r.s && r.top >= 0 ? fmt(r.top, 1) : "—"}</td>
      <td>${r.s && r.attempts ? `${r.passes}/${r.attempts}` : "—"}</td>
    </tr>`).join("") || `<tr><td colspan="6" class="table-empty">No hay jugadores disponibles para este partido.</td></tr>`;
}

function drawEvents() {
  const d = state.data;
  const [fa, fb] = windowFrames();
  const evs = d.events.filter((e) => e.frame >= fa && e.frame <= fb);
  $("cAll").textContent = `(${evs.length})`;
  $("cPass").textContent = `(${evs.filter((e) => e.type === "pass").length})`;
  $("cTurn").textContent = `(${evs.filter((e) => e.type === "turnover").length})`;
  const list = evs.filter((e) => state.filter === "all" || e.type === state.filter).reverse();
  $("eventsList").innerHTML = list.length ? list.map((e) => {
    const s = d.tracks[e.src], t = d.tracks[e.dst];
    return `<div class="event" tabindex="0" data-pulsa data-frame="${e.frame}">
      <span class="mono small muted" title="vídeo ${mmss(e.t)}">${clockOr(state.data?.meta, e.t)}</span>
      <span class="badge ${e.type}">${e.type === "pass" ? "pase" : "pérdida"}</span>
      <span class="who"><i style="background:${colorOf(s)}"></i>${esc(nameOf(s))} <svg class="icon event-arrow" viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4 10h12m-4-4 4 4-4 4"/></svg> <span style="color:${colorOf(t)}">${esc(nameOf(t))}</span></span>
    </div>`;
  }).join("") : `<div class="none">Todavía no hay eventos en este intervalo.</div>`;
}

// ---------- momentos tácticos ----------
const labelIndex = () => (state._li ??= new Map(state.data.tracks.map((t, i) => [t.label, i])));
const nameOfLabel = (l) => {
  const ti = labelIndex().get(l), pn = ti != null ? nombreGlobal(state.data.tracks[ti]) : null;
  if (state.match?.players?.[l] || pn) return state.match?.players?.[l] || pn;
  if (!state.unstable) return playerName(state.match, l);
  // sin identidad estable no tiene sentido "B3391": se nombra por equipo (o árbitro)
  if (/^REF/.test(l)) return "el árbitro";
  const t = l.startsWith("A") ? "A" : l.startsWith("B") ? "B" : null;
  return t ? `un jugador de ${teamName(t)}` : "un jugador";
};

function filteredMoments() {
  const { team, kind, type } = state.mom;
  return (state.data.moments || []).filter((m) =>
    (team === "all" || m.team === team) && (kind === "all" || m.kind === kind) && (!type || m.type === type));
}

function drawMoments() {
  const all = state.data.moments || [];
  const fb = state.match.feedback || {};
  const { team, kind } = state.mom;
  const base = all.filter((m) => (team === "all" || m.team === team) && (kind === "all" || m.kind === kind));
  const counts = {};
  for (const m of base) counts[m.type] = (counts[m.type] || 0) + 1;
  $("momTypes").innerHTML = Object.entries(counts).sort((a, b) => b[1] - a[1]).map(([t, c]) =>
    `<button class="mom-type ${state.mom.type === t ? "on" : ""}" data-mtype="${t}">${MOMENT_TYPES[t]?.title || t}<b>${c}</b></button>`).join("");
  const full = filteredMoments();
  const LIMIT = 8;   // por tipo: un entrenador revisa los más claros, no cientos
  let list = full;
  if (!state.mom.showAll && full.length > 30) {
    const byType = {};
    for (const m of [...full].sort((a, b) => (b.score || 0) - (a.score || 0))) {
      (byType[m.type] = byType[m.type] || []).length < LIMIT && byType[m.type].push(m);
    }
    list = Object.values(byType).flat().sort((a, b) => a.t - b.t);
  }
  const more = full.length - list.length;
  // M-10: cuántos ha revisado; sus votos son la única medida de si estos avisos sirven
  const revisados = all.filter((m) => fb[m.id] === "ok" || fb[m.id] === "ko").length;
  const aviso = all.length ? `<p class="small muted mom-votos">Revisados ${revisados} de ${all.length}. Marca cada momento como correcto o descártalo: así se sabe qué avisos sirven.</p>` : "";
  $("momList").innerHTML = aviso + (list.length ? `${more > 0 ? `<p class="small muted mom-more">Mostrando los ${list.length} más claros (hasta ${LIMIT} por tipo). <button class="btn sm ghost" id="momAll">Ver los ${full.length}</button></p>` : ""}` + list.map((m) => {
    const f = fb[m.id];
    return `<div tabindex="0" data-pulsa class="moment ${state.mom.active === m.id ? "active" : ""} ${f === "ko" ? "dismissed" : ""}" data-mid="${esc(m.id)}">
      <span class="t" title="vídeo ${mmss(m.t)}">${clockOr(state.data?.meta, m.t)}</span>
      <div><div class="h"><i style="background:${teamInfo(state.match, m.team).color}"></i>${MOMENT_TYPES[m.type]?.title || m.type}
        <span class="k ${m.kind}">${m.kind}</span><span class="muted small" style="font-weight:400">${esc(teamInfo(state.match, m.team).name)}</span></div>
        <div class="d">${momentText(m, nameOfLabel)}</div></div>
      <div class="fb"><button class="ok ${f === "ok" ? "on" : ""}" data-fb="ok" title="Correcto" aria-label="Marcar como correcto"><svg class="icon" viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="m4 10 4 4 8-8"/></svg></button><button class="ko ${f === "ko" ? "on" : ""}" data-fb="ko" title="No es un fallo" aria-label="Marcar como no es un fallo"><svg class="icon" viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M5 5l10 10M15 5L5 15"/></svg></button></div>
    </div>`;
  }).join("") : `<div class="none" style="padding:18px;color:var(--muted);text-align:center">No hay momentos con estos filtros.</div>`);
}

function setupMoments() {
  const ms = state.data.moments || [];
  $("momCount").textContent = ms.length ? ms.filter((m) => m.kind === "fallo").length : "";
  const our = state.match.our;
  $("momTeam").innerHTML = [["all", "Ambos", null], ["A", teamInfo(state.match, "A").name, "A"], ["B", teamInfo(state.match, "B").name, "B"]]
    .map(([v, n, k]) => `<button class="seg-btn ${state.mom.team === v ? "active" : ""}" data-mteam="${v}">${k ? `<i style="background:${teamInfo(state.match, k).color}"></i>` : ""}${esc(n)}${k === our ? " (tú)" : ""}</button>`).join("");
}

// Recuadro de referencia de un jugador con nombre puesto a mano: [fotograma, x1, y1, x2, y2]. Al volver a analizar el
// partido los tracks cambian de número y de etiqueta; con este recuadro el nombre se vuelve a poner en el jugador que
// esté en ese sitio en ese fotograma (export_web.py). Se busca en el fotograma actual o en el más cercano con recuadro.
function refBox(i) {
  const B = state.data.boxes, f0 = state.frame;
  for (let d = 0; d < 300; d++) {
    for (const f of d ? [f0 - d, f0 + d] : [f0]) {
      const b = (B[f] || []).find((x) => x[0] === i);
      if (b) return [f, ...b.slice(1, 5).map((v) => Math.round(v))];
    }
  }
  return null;
}

// Parte del vídeo con calibración válida: control de líneas y, además, la cámara donde de verdad está
function validShare(m) {
  const g = m.calibration_gate?.valid_share;
  if (g == null) return null;
  return g * (m.camera_position?.kept_share ?? 1);
}

// «Revisa en 2 minutos»: con vídeo amateur, lo que el análisis no puede decidir solo (equipo de cada jugador,
// dorsales repetidos). Se puede cerrar; se recuerda por partido.
async function showReviewCard() {
  const el = $("reviewCard"), key = `pizarra.review.${state.id}`;
  try { if (localStorage.getItem(key) === "1") return; } catch { /* */ }
  const ts = state.data.tracks || [];
  const dorsal = ts.filter((t) => t.pname_src === "dorsal").length;
  if (!state.unstable && !dorsal) return;                       // partido profesional o sin dudas: no hace falta
  const id = encodeURIComponent(state.id), hechos = Object.keys(state.match.track_roles || {}).length;
  const pista = await fetch(`data/${id}_pista_equipos.json`).then((r) => (r.ok ? r.json() : null)).catch(() => null);
  const nPista = pista ? Object.keys(pista).length : 0;
  el.innerHTML = `<button class="x" title="Cerrar" aria-label="Cerrar">×</button><b>Revisa en 2 minutos</b> para que las cifras por jugador sean fiables:
    <ol><li><a href="equipos.html?id=${id}">Equipos</a>: un clic en cada jugador que esté en el equipo equivocado (o sea portero o árbitro).${hechos ? ` <span class="done">✓ ${hechos} corregidos</span>` : nPista ? ` <span class="pista-n">${nPista} con propuesta</span>` : ""}</li>
    ${dorsal ? `<li><a href="informe.html?id=${id}">Informe</a>: los «(?)» son el mismo dorsal leído en dos jugadores a la vez; haz clic y corrige el nombre.</li>` : ""}</ol>`;
  el.hidden = false;
  el.querySelector(".x").onclick = () => { el.hidden = true; try { localStorage.setItem(key, "1"); } catch { /* */ } };
}

// Aviso si las líneas del campo proyectadas no caen sobre las reales: posiciones y distancias no fiables
function showCalibWarning(c) {
  const el = $("calibWarn");
  const enc = state.data.meta.encuadre;
  if (enc?.cercano) {
    // plano cercano (móvil en la banda, cámara a ras de campo): no se ven las líneas ni a la mayoría de jugadores
    el.className = "calib-warn bad";
    el.innerHTML = `<span><b>Este vídeo está grabado demasiado cerca del juego</b> (cámara en mano o a ras de campo): no se ven las líneas del campo ni a la mayoría de jugadores, así que las posiciones, distancias y fases no son fiables. Para analizar un partido, graba desde un punto alto (grada, trípode de 4–6 m o cámara tipo Veo) con el campo entero o media parte a la vista.</span>`;
    el.hidden = false;
    return;
  }
  const g = state.data.meta.calibration_gate;
  const share = validShare(state.data.meta);
  const partial = share != null && share < 0.85;
  const falta = state.data.meta.calibration?.next_mark;            // zona del campo sin ninguna imagen marcada
  const floja = c && ["mala", "dudosa"].includes(c.label);
  if (!floja && !partial && falta == null) { el.hidden = true; return; }
  const pct = Math.round(100 * (c?.score || 0));
  el.className = `calib-warn ${c?.label === "mala" || (share != null && share < 0.5) ? "bad" : ""}`;
  const alAzar = c?.label === "mala" && c.advantage != null;      // encaja como un campo puesto al azar: ni el % de vídeo válido vale
  const what = alAzar
    ? `<b>El campo no está bien situado en este vídeo.</b> Las líneas dibujadas coinciden con las del césped casi como si se hubieran puesto al azar. No te fíes de las posiciones, distancias, velocidades ni fases hasta calibrarlo.`
    : partial
    ? `<b>El campo solo está bien situado en el ${Math.round(100 * share)} % del vídeo.</b> En el resto no se muestran posiciones ni se cuentan métricas (mejor un hueco que un dato falso).`
    : !floja
    ? `<b>Falta marcar un lado del campo.</b> Ahí la posición de los jugadores es menos fiable que en el resto.`
    : c.advantage != null
    ? `<b>La calibración del campo parece ${c.label}</b>: algunas líneas, el círculo o las áreas no caen donde están pintados. Las posiciones, distancias, velocidades y fases pueden no ser fiables.`
    : `<b>La calibración del campo parece ${c.label}</b>: solo el ${pct} % de las líneas proyectadas coincide con las del césped. Las posiciones, distancias, velocidades y fases pueden no ser fiables.`;
  const tip = share != null && share < 0.3
    ? " Si casi no se ven líneas (cámara baja o muy cerca del juego), marcar puntos no basta: para el próximo partido graba desde un punto alto (grada o trípode de 4–6 m) con media parte del campo a la vista."
    : "";
  const proponer = [...new Set([...(falta != null ? [falta] : []), ...(c?.worst || [])])];
  el.innerHTML = `<span>${what} Marca unos puntos en los fotogramas que se proponen para mejorarla.${tip}</span>
    <a class="btn sm primary" href="calibrar.html?id=${encodeURIComponent(state.id)}${proponer.length ? `&frames=${proponer.join(",")}` : ""}">Calibrar el campo</a>`;
  el.hidden = false;
}

// Partidos analizados con una versión que dejaba a cero distancias y posesión: se rehacen las cuentas sin repetir el análisis
function showCifrasWarning() {
  const el = $("cifrasWarn"), d = state.data, eq = d.summary?.teams || {};
  const afectado = (d.meta.frame_stride || 1) > 1 && d.meta.frames > 60 * d.meta.fps && d.tracks.length > 10
    && ["A", "B"].every((t) => eq[t]?.distance_km === 0 && !eq[t]?.possession_pct);
  // antes del suavizado 2, el temblor de una cámara baja se sumaba como metros corridos (research/suavizado)
  const antiguo = !(d.meta.position_smoothing >= 2) && ["A", "B"].some((t) => eq[t]?.distance_km > 0);
  const equipos = !d.meta.team_split && d.tracks.length > 10;      // equipos votados una sola vez por jugador (analytics/equipos.py)
  if (!(afectado || antiguo || equipos) || state.match.status !== "ready") { el.hidden = true; return; }
  el.classList.toggle("bad", afectado);
  el.innerHTML = `<span>${afectado ? "<b>Las distancias, velocidades y posesión de este partido están vacías por un fallo de Pizarra ya corregido.</b> Se arregla sin volver a analizar el vídeo: tarda unos minutos."
      : !antiguo ? "<b>Ahora Pizarra distingue mejor de qué equipo es cada jugador.</b> En este partido alguno puede contar para el rival. Se corrige en unos minutos, sin volver a analizar el vídeo; tus cambios de equipos y nombres se conservan."
      : "<b>Ahora Pizarra mide mejor las distancias y las velocidades.</b> En este partido pueden salir de más, sobre todo si la cámara estaba baja. Se rehacen en unos minutos, sin volver a analizar el vídeo."}</span>
    <button class="btn sm primary" id="cifrasBtn">Actualizar cifras</button>`;
  el.hidden = false;
  $("cifrasBtn").onclick = async () => {
    $("cifrasBtn").disabled = true;
    try {
      await api(`/api/matches/${encodeURIComponent(state.id)}/metrics`, { method: "POST" });
      el.innerHTML = "<span>Actualizando las cifras… La página se recarga sola al terminar.</span>";
      const espera = async () => {
        const m = await api(`/api/matches/${encodeURIComponent(state.id)}`).catch(() => null);
        if (!m || ["queued", "processing"].includes(m.status)) { setTimeout(espera, 4000); return; }
        if (m.analysis_error) { el.innerHTML = `<span>${esc(m.analysis_error)}</span>`; return; }
        location.reload();
      };
      setTimeout(espera, 4000);
    } catch (e) { $("cifrasBtn").disabled = false; toast(e.message, 6000); }
  };
}

// Qué procesos ha recibido este partido (para saber cuánto fiarse de cada cifra)
function processSummary(m) {
  const out = [];
  const cal = m.calibration?.method;
  out.push(cal === "pnlcalib_keyframes" ? `calibración automática por fotogramas clave (${fmt(100 * (m.calibration.coverage || 0))} % del vídeo)`
    : cal === "marcas" ? `calibración con ${m.calibration.anchors} imágenes marcadas y las líneas del césped (cámara que gira sin cambiar de sitio)`
    : m.fixed_camera ? "calibración manual de cámara fija" : "calibración por puntos del campo");
  if (m.calibration?.pitch) out.push(`medidas del campo sacadas del vídeo: ${fmt(m.calibration.pitch.length, 1)} × ${fmt(m.calibration.pitch.width, 1)} m`);
  if (validShare(m) != null) out.push(`control automático de calibración superado en el ${Math.round(100 * validShare(m))} % del vídeo (el resto, sin datos)`);
  if (m.camera_position?.fixed) out.push(`cámara fija localizada (se descartan los fotogramas cuya calibración la pone en otro sitio)`);
  if (m.calibration_check?.advantage != null) out.push(`calibración ${m.calibration_check.label} (encaje con las líneas: ${Math.round(100 * m.calibration_check.advantage)} de 100, donde 0 es como al azar)`);
  else if (m.calibration_check?.score != null) out.push(`calibración ${m.calibration_check.label} (${Math.round(100 * m.calibration_check.score)} % de líneas coincidentes)`);
  out.push((m.frame_stride || 1) > 1 ? `se analiza 1 de cada ${m.frame_stride} fotogramas` : "se analizan todos los fotogramas");
  if (m.team_split?.cortes != null) out.push("equipos comprobados varias veces por jugador, no una sola");
  if (m.stitching) out.push("tramos de jugadores unidos");
  if (m.reid) out.push(`re-identificación (${fmt(m.reid.clean?.dropped || 0)} personas fuera del campo quitadas, ${fmt(m.reid.link?.links || 0)} uniones)`);
  if (m.ball_static_objects?.length) out.push(`${m.ball_static_objects.length} objetos fijos descartados como balón`);
  if (m.possession_hold_s) out.push(`balón suelto: sin dueño tras ${m.possession_hold_s} s sin nadie cerca`);
  return out.join(" · ");
}

function drawExportMeta() {
  const m = state.data.meta;
  const items = [
    ["Vídeo", state.match.filename || m.video], ["Resolución", `${m.width}×${m.height} @ ${m.fps} fps`],
    ["Duración", `${mmss(m.seconds)} (${fmt(m.frames)} frames)`],
    ["Procesado", `${mmss(m.processing_seconds)} · ${fmt(m.processing_fps, 1)} fps · ${String(m.device).toUpperCase()}`],
    ["Homografía válida", `${fmt(100 * m.homography_coverage)} % de frames`],
    ["Balón", m.ball_located_pct != null
      ? `detectado en vídeo en el ${fmt(m.ball_measured_pct, 1)} % de los fotogramas · situado en el campo en el ${fmt(m.ball_located_pct, 1)} % (incluye interpolación). Cuenta todo el vídeo, también con el juego parado; lejos y con público detrás, el balón se ve menos`
      : `detectado en el ${fmt(100 * m.ball_detection_coverage)} % de los fotogramas analizados`],
    ["Cortes de cámara", m.camera_cuts.length ? fmt(m.camera_cuts.length) : "ninguno"],
    ["Campo", `${m.pitch_m[0]} × ${m.pitch_m[1]} m`],
    ["Procesos aplicados", processSummary(m)],
  ];
  $("metaList").innerHTML = items.map(([k, v]) => `<dt>${k}</dt><dd>${esc(v)}</dd>`).join("");
}

function exportData(kind) {
  if (kind === "metrica" || kind === "sportscode") {          // archivos del servidor (tools/exportar.py)
    const url = `/api/matches/${encodeURIComponent(state.id)}/export/${kind}`;
    const name = kind === "metrica" ? `pizarra_${state.id}_tracking_metrica.zip` : `pizarra_${state.id}_cortes_sportscode.xml`;
    if (window.pywebview?.api?.save_file) {
      window.pywebview.api.save_file(url, name).then((r) => toast(r.ok ? `Guardado en Descargas: ${name}` : `No se pudo guardar: ${r.error}`, 5000));
    } else { const a = document.createElement("a"); a.href = url; a.download = name; a.click(); }
    return;
  }
  const d = state.data;
  const [fa, fb] = windowFrames();
  let name, body, type = "text/csv";
  const tr = (s) => (window.t ? window.t(s) : s), csv = ([cab, ...filas]) => Coach.csv([cab.map((x) => (window.PIZARRA_LANG === "en" && { de: "from", a: "to" }[x]) || tr(x)), ...filas]);   // cabecera en el idioma de la interfaz
  const team = (t) => (t.role === "referee" ? tr("Árbitro") : teamName(t.team));
  if (kind === "players") {
    name = `pizarra_${state.id}_jugadores.csv`;
    body = csv([["jugador", "etiqueta", "equipo", "rol", "distancia_m", "m_por_min", "alta_intensidad_m", "sprints", "punta_kmh", "toques", "pases_completados", "pases_intentados"],
      ...d.tracks.map((t) => { const s = playerStats(t, fa, fb); return [nameOf(t), t.label, team(t), t.role, s?.dist, s?.mpm, s?.hiDist, s?.sprints, s?.top, s?.touches, s?.passes, s?.attempts]; })]);
  } else if (kind === "roles") {
    name = `pizarra_${state.id}_puestos.csv`;
    const rows = [["equipo", "dibujo", "puesto", "jugador", "minutos", "distancia_m", "m_por_min", "m_por_min_con_balon", "m_por_min_sin_balon", "alta_intensidad_m", "sprints", "punta_kmh", "m_min_0_15", "m_min_15_30", "m_min_30_45", "m_min_45_60", "m_min_60_75", "m_min_75_90"]];
    for (const k of ["A", "B"]) {
      const r = d.roles?.[k]; if (!r?.available) continue;
      for (const x of r.roles) rows.push([teamName(k), r.formation, tr(x.name), roleNameOf(k, x.name), x.minutes, x.distance_m, x.m_per_min, x.m_per_min_in, x.m_per_min_out, x.high_intensity_m, x.sprints, x.top_speed_kmh, ...Array.from({ length: 6 }, (_, i) => x.m_per_min_by_15?.[i] ?? null)]);
    }
    body = csv(rows);
  } else if (kind === "events") {
    name = `pizarra_${state.id}_eventos.csv`;
    body = csv([["minuto_video", "segundo_video", "minuto_partido", "tipo", "de", "a", "equipo"], ...d.events.map((e) => {
      const mc = matchClock(d.meta, e.t);
      return [mmss(e.t), e.t, mc == null ? "" : mmss(mc), tr(e.type === "pass" ? "pase" : "pérdida"), nameOf(d.tracks[e.src]), nameOf(d.tracks[e.dst]), teamName(e.team)];
    })]);
  } else if (kind === "tracks") {
    name = `pizarra_${state.id}_trayectorias.csv`;
    const rows = [["frame", "segundo", "jugador", "equipo", "rol", "x_m", "y_m", "velocidad_kmh", "origen"]];
    const estimada = tr("estimada"), medida = tr("medida");
    for (const t of d.tracks) for (let k = 0; k < t.x.length; k++) if (t.x[k] != null)
      rows.push([t.f0 + k, (t.f0 + k) / state.fps, nameOf(t), team(t), t.role, t.x[k], t.y[k], t.v[k], isEst(t, t.f0 + k) ? estimada : medida]);
    body = csv(rows);
  } else {
    name = `pizarra_${state.id}.json`; type = "application/json"; body = JSON.stringify({ match: state.match, ...d });
  }
  downloadText(name, type, body);
}

function downloadText(name, type, body) {
  if (window.pywebview?.api?.save_text) {                     // en la app de Mac la descarga de un blob no hace nada
    window.pywebview.api.save_text(name, body).then((r) => toast(r.ok ? `Guardado en Descargas: ${name}` : `No se pudo guardar: ${r.error}`, 5000));
    return;
  }
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([body], { type })); a.download = name; a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

// ---------- render global ----------
let activeTab = "overview";
function renderAll(force = false) {
  if (!state.data) return;
  if (!force && state.frame === state.lastDrawn) return;
  state.lastDrawn = state.frame;
  state.quality?.(force);
  const mc = matchClock(state.data?.meta, state.frame / state.fps);
  $("timeLabel").textContent = `${mmss(state.frame / state.fps)} / ${mmss(state.n / state.fps)}` +
    (mc == null ? "" : ` · min ${mmss(mc)}`);
  const [fa, fb] = windowFrames();
  $("rangeLabel").textContent = `${mmss(fa / state.fps)}–${mmss(fb / state.fps)}`;
  const ps = possessionStats(0, fb), pa = ps.pct;
  // resultado leído del marcador de la retransmisión en este instante (A a la izquierda, B a la derecha)
  const sb = state.data.meta?.scoreboard, sl = sb?.score || [];
  if (sl.length) {
    const cur = [...sl].reverse().find((x) => x.frame <= state.frame) || sl[0];
    const [l, r] = cur.score, [ga, gb] = sb.left_is === "B" ? [r, l] : [l, r];
    $("mhPoss").innerHTML = `<div class="big">${ga} – ${gb}</div><div class="lbl">marcador${pa != null ? ` · posesión ${fmt(pa)}–${fmt(100 - pa)} %` : ""}</div>`;
  } else if (state.match.result) {                      // resultado final introducido (sin marcador en el vídeo)
    const r = state.match.result;
    $("mhPoss").innerHTML = `<div class="big">${r.A} – ${r.B}</div><div class="lbl">resultado final${pa != null ? ` · posesión ${fmt(pa)}–${fmt(100 - pa)} %` : ""}</div>`;
  } else {
    $("mhPoss").innerHTML = `<div class="big">${pa != null ? `${fmt(pa)} – ${fmt(100 - pa)}` : "—"}</div><div class="lbl">posesión %${pa != null ? ` ${possessionNote(ps.assigned / ps.frames)}` : ""}</div>`;
  }
  drawOverlay(); drawMinimap(); drawTimeline(); drawPlayer();
  if (activeTab === "overview") drawOverview();
  else if (activeTab === "players") drawPlayersTable();
  else if (activeTab === "events") drawEvents();
}

function renderMomentsTab() { if (activeTab === "moments") drawMoments(); if (activeTab === "phases") drawPhases(); }

// ---------- fases de juego y "pregúntale al partido" ----------
const PHASE_TYPES = { transicion_ofensiva: "Transición ofensiva", ataque_estatico: "Ataque estático", llegada_area: "Llegada al área" };
const PHASE_OUTCOMES = { area: "llegó al área", ultimo_tercio: "llegó al último tercio", perdida: "perdió el balón", sin_llegada: "no llegó" };
const EVENT_TYPES = { pass: "Pase", turnover: "Pérdida" };
const SOURCES = { fases: "Fases", momentos: "Momentos tácticos", eventos: "Pases y pérdidas" };
const TYPE_TITLES = { ...PHASE_TYPES, ...Object.fromEntries(Object.entries(MOMENT_TYPES).map(([k, v]) => [k, v.title])), ...EVENT_TYPES };
const SOURCE_TYPES = { fases: Object.keys(PHASE_TYPES), momentos: Object.keys(MOMENT_TYPES), eventos: Object.keys(EVENT_TYPES) };
const ASK_EXAMPLES = ["Ataques recibidos en transición", "Tiempo en ataque estático", "¿Cuántas transiciones nuestras llegaron al área?", "Pérdidas en la segunda parte"];

function defaultPhaseFilter() {
  return { fuente: "fases", tipos: Object.keys(PHASE_TYPES), equipo: null, resultados: null, desde_min: null, hasta_min: null,
    orden: "tiempo", limite: null, metrica: "lista", explicacion: "" };
}

function phaseItems(f) {
  const d = state.data, fps = state.fps;
  let items;
  if (f.fuente === "fases") items = (d.phases || []).map((p) => ({ ...p, src: "fases" }));
  else if (f.fuente === "momentos") items = (d.moments || []).map((m) => ({ ...m, src: "momentos", start: m.start ?? Math.round(m.t * fps) }));
  else items = (d.events || []).map((e) => ({ ...e, src: "eventos", t: e.t, start: e.frame, dur: 0, id: `ev-${e.frame}-${e.type}` }));
  return items.filter((x) => f.tipos.includes(x.type) && (!f.equipo || x.team === f.equipo)
    && (!f.resultados || f.resultados.includes(x.outcome))
    && inMinutes(f, x))
    .sort((a, b) => (f.orden === "duracion" ? (b.dur || 0) - (a.dur || 0) : f.orden === "gravedad" ? (b.score || 0) - (a.score || 0) : a.t - b.t));
}

function phaseText(x) {
  if (x.src === "fases") {
    const out = PHASE_OUTCOMES[x.outcome] || "";
    if (x.type === "transicion_ofensiva") return `Recupera a ${fmt(x.extra?.inicio_m)} m de su portería y avanza ${fmt(x.value)} m en ${fmt(Math.min(x.dur, state.data.phase_thresholds?.trans_window_s || 10), 1)} s: ${out}.`;
    if (x.type === "ataque_estatico") return `${fmt(x.value, 1)} s con el balón en campo rival y ${x.extra?.rivales_detras ?? "?"} de ${x.extra?.rivales_visibles ?? "?"} rivales visibles por detrás del balón: ${out}.`;
    return "El balón entra en el área rival con el equipo en posesión.";
  }
  if (x.src === "momentos") return momentText(x, nameOfLabel);
  return x.type === "pass" ? "Pase entre compañeros." : "Pérdida de balón.";
}

function drawPhases() {
  const d = state.data, S = d.phase_summary || {};
  if (!state.phFilter) state.phFilter = defaultPhaseFilter();
  const f = state.phFilter;
  const mm = (s) => (s == null ? "—" : s >= 60 ? `${Math.floor(s / 60)} min ${String(Math.round(s % 60)).padStart(2, "0")} s` : `${fmt(s, 0)} s`);
  $("phSummary").innerHTML = ["A", "B"].map((k) => {
    const x = S[k] || {}, t = teamInfo(state.match, k);
    return `<div class="ph-team"><div class="ph-name"><i style="background:${t.ui}"></i>${esc(t.name)}</div>
      <div class="ph-kpis">
        <button class="ph-kpi" data-q='{"fuente":"fases","tipos":["ataque_estatico"],"equipo":"${k}","metrica":"tiempo_total"}'><b>${mm(x.static_attack_s)}</b><span>en ataque estático${x.static_attack_pct != null ? ` · ${fmt(x.static_attack_pct, 1)} % de su posesión` : ""}</span></button>
        <button class="ph-kpi" data-q='{"fuente":"fases","tipos":["transicion_ofensiva"],"equipo":"${k}"}'><b>${x.transitions ?? "—"}</b><span>transiciones ofensivas · ${x.transitions_to_box ?? 0} llegan al área</span></button>
        <button class="ph-kpi" data-q='{"fuente":"fases","tipos":["transicion_ofensiva"],"equipo":"${k === "A" ? "B" : "A"}"}'><b>${x.transitions_received ?? "—"}</b><span>ataques recibidos en transición · ${x.transitions_received_to_box ?? 0} llegan al área</span></button>
        <button class="ph-kpi" data-q='{"fuente":"fases","tipos":["llegada_area"],"equipo":"${k}"}'><b>${x.box_entries ?? "—"}</b><span>llegadas al área</span></button>
      </div></div>`;
  }).join("");
  $("askExamples").innerHTML = ASK_EXAMPLES.map((q) => `<button class="chip" data-ask="${esc(q)}">${esc(q)}</button>`).join("");
  // filtros editables (lo que se ha entendido, a la vista y corregible)
  const opt = (v, cur, label) => `<option value="${v}" ${String(cur) === String(v) ? "selected" : ""}>${esc(label)}</option>`;
  const tipoSel = f.tipos.length === 1 ? f.tipos[0] : "*";
  $("phFilters").innerHTML = `
    <select id="phSrc" class="mini-select" aria-label="Fuente">${Object.entries(SOURCES).map(([k, v]) => opt(k, f.fuente, v)).join("")}</select>
    <select id="phType" class="mini-select" aria-label="Tipo">${opt("*", tipoSel, "Todos los tipos")}${SOURCE_TYPES[f.fuente].map((t) => opt(t, tipoSel, TYPE_TITLES[t] || t)).join("")}</select>
    <select id="phTeam" class="mini-select" aria-label="Equipo">${opt("", f.equipo || "", "Los dos equipos")}${["A", "B"].map((k) => opt(k, f.equipo || "", teamName(k))).join("")}</select>
    ${f.fuente === "fases" ? `<select id="phOut" class="mini-select" aria-label="Resultado">${opt("", (f.resultados || [""])[0], "Cualquier resultado")}${Object.entries(PHASE_OUTCOMES).map(([k, v]) => opt(k, (f.resultados || [""])[0], v)).join("")}</select>` : ""}
    <select id="phHalf" class="mini-select" aria-label="Parte">${opt("", f.desde_min ? "2" : f.hasta_min ? "1" : "", "Todo el partido")}${opt("1", f.desde_min ? "2" : f.hasta_min ? "1" : "", "Primera parte")}${opt("2", f.desde_min ? "2" : f.hasta_min ? "1" : "", "Segunda parte")}</select>`;
  const items = phaseItems(f);
  const total = items.reduce((s, x) => s + (x.dur || 0), 0);
  $("phCount").textContent = (d.phases || []).length || "";
  const head = f.metrica === "tiempo_total" ? `<b>${mm(total)}</b> en total · ${items.length} tramos`
    : f.metrica === "conteo" ? `<b>${items.length}</b>` : `${items.length} resultados`;
  $("askAnswer").hidden = !f.explicacion && f.metrica === "lista";
  const entendido = window.PIZARRA_LANG === "en" && window.PIZARRA_FILTRO_EN && / de /.test(f.explicacion) ? window.PIZARRA_FILTRO_EN(f, teamName) : f.explicacion;
  $("askAnswer").innerHTML = `<div class="ans-main">${head}</div>${f.explicacion ? `<div class="small muted">He entendido: ${esc(entendido)}${state.phTranslator ? ` <span class="faint">(${esc(state.phTranslator)})</span>` : ""}</div>` : ""}`;
  const shown = f.limite ? items.slice(0, f.limite) : items.slice(0, 300);
  $("phList").innerHTML = shown.length ? shown.map((x) => {
    const t = teamInfo(state.match, x.team);
    return `<div tabindex="0" data-pulsa class="moment ph" data-f="${x.start}">
      <span class="t" title="vídeo ${mmss(x.t)}">${clockOr(state.data?.meta, x.t)}</span>
      <div><div class="h"><i style="background:${t.ui}"></i>${esc(TYPE_TITLES[x.type] || x.type)}
        ${x.outcome ? `<span class="k ${x.outcome === "area" ? "acierto" : x.outcome === "perdida" ? "fallo" : ""}">${esc(PHASE_OUTCOMES[x.outcome] || "")}</span>` : ""}
        <span class="muted small" style="font-weight:400">${esc(t.name)}${x.dur ? ` · ${fmt(x.dur, 1)} s` : ""}</span></div>
        <div class="d">${phaseText(x)}</div></div></div>`;
  }).join("") + (items.length > shown.length ? `<p class="small muted">Y ${items.length - shown.length} más.</p>` : "")
    : `<div class="none" style="padding:18px;color:var(--muted);text-align:center">No hay jugadas con estos filtros.</div>`;
  const upd = (patch) => { state.phFilter = { ...state.phFilter, ...patch, explicacion: "" }; state.phTranslator = null; drawPhases(); };
  $("phSrc").onchange = (e) => upd({ fuente: e.target.value, tipos: SOURCE_TYPES[e.target.value], resultados: null });
  $("phType").onchange = (e) => upd({ tipos: e.target.value === "*" ? SOURCE_TYPES[f.fuente] : [e.target.value] });
  $("phTeam").onchange = (e) => upd({ equipo: e.target.value || null });
  if ($("phOut")) $("phOut").onchange = (e) => upd({ resultados: e.target.value ? [e.target.value] : null });
  $("phHalf").onchange = (e) => upd({ desde_min: e.target.value === "2" ? 46 : null, hasta_min: e.target.value === "1" ? 48 : null });
}

// ¿Está la jugada dentro de los minutos pedidos? Con marcador, minutos del reloj del partido. Sin marcador, «primera
// parte» / «segunda parte» (46' / 48' del filtro) se resuelven con el cambio de campo de los equipos si se vio: un vídeo
// entero puede empezar antes del saque o incluir el descanso.
function inMinutes(f, x) {
  const d = state.data, clock = matchClock(d.meta, x.t), ht = d.roles?.halftime_frame;
  if (clock == null && ht != null) {
    if (f.desde_min === 46 && f.hasta_min == null) return x.start >= ht;
    if (f.hasta_min === 48 && f.desde_min == null) return x.start < ht;
  }
  const m = clock ?? x.t;
  return (f.desde_min == null || m >= f.desde_min * 60) && (f.hasta_min == null || m <= f.hasta_min * 60);
}

async function askMatch(q) {
  $("askInput").value = q;
  $("askBtn").disabled = true; $("askBtn").setAttribute("aria-busy", "true");
  try {
    const r = await api("/api/ask", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ id: state.id, q }) });
    state.phFilter = { ...defaultPhaseFilter(), ...r.filtro }; state.phTranslator = r.traductor;
    drawPhases();
  } catch (e) { toast(`No se pudo interpretar la pregunta: ${e.message}`); }
  finally { $("askBtn").disabled = false; $("askBtn").removeAttribute("aria-busy"); }
}

const frameFromTime = (t) => Math.max(0, Math.min(state.n - 1, Math.floor(t * state.fps + 1e-3)));

// ---------- narración automática (inglés): pista de audio aparte, sincronizada con el vídeo ----------
async function setupVoice() {
  if (state.match?.commentary === false) return;                              // el servidor sabe si hay narración
  const base = `data/${encodeURIComponent(state.id)}_commentary_en`;
  try { state.voice = await api(`${base}.json`); } catch { return; }          // partido sin narración: no hay botón
  const audio = new Audio(`${base}.m4a`); audio.preload = "none";
  const btn = $("voiceBtn"); btn.hidden = false;
  const off = state.voice.offset || 0;
  const sync = () => { if (Math.abs(audio.currentTime - (video.currentTime - off)) > 0.25) audio.currentTime = Math.max(0, video.currentTime - off); };
  state.voice.sync = sync;
  const set = (on) => {
    state.voice.on = on; btn.classList.toggle("on", on); btn.setAttribute("aria-pressed", String(on));
    $("caption").hidden = !on;
    if (on) { audio.playbackRate = video.playbackRate; sync(); if (!video.paused) audio.play().catch(() => {}); } else audio.pause();
  };
  btn.onclick = () => set(!state.voice.on);
  video.addEventListener("play", () => { if (state.voice.on) { sync(); audio.play().catch(() => {}); } });
  video.addEventListener("pause", () => audio.pause());
  video.addEventListener("seeked", () => state.voice.on && sync());
  video.addEventListener("ratechange", () => (audio.playbackRate = video.playbackRate));
}

function drawCaption() {
  const v = state.voice;
  if (!v?.on) return;
  const t = video.currentTime;
  const l = v.lines.find((x) => t >= x.t && t < x.t + x.dur + (x.cut ? 0 : 0.6));
  const el = $("caption");
  el.textContent = l ? l.text : ""; el.style.visibility = l ? "visible" : "hidden";
  el.classList.toggle("co", !!l && l.speaker === "co");               // comentarista: otra voz, otro estilo
  if (!video.paused && (state._vs = (state._vs || 0) + 1) % 30 === 0) v.sync();   // corrige la deriva cada ~1 s
}

function loop() {
  const tick = (now, meta) => { state.frame = frameFromTime(meta ? meta.mediaTime : video.currentTime); renderAll(); drawCaption(); schedule(); };
  const schedule = () => (video.requestVideoFrameCallback ? video.requestVideoFrameCallback(tick) : requestAnimationFrame(() => tick()));
  schedule();
}

function seekFrame(f) {
  f = Math.max(0, Math.min(state.n - 1, f));
  state.frame = f; video.currentTime = (f + 0.5) / state.fps; renderAll(true);
}

function select(i) {
  state.selected = i;
  $("renameForm").hidden = true;
  renderAll(true);
}

async function saveMatch(fields) {
  state.match = await api(`/api/matches/${encodeURIComponent(state.id)}`, {
    method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify(fields),
  });
}

// Nombres puestos a mano que, al volver a analizar, no encontraron a su jugador: se avisa hasta que se recolocan
function showLostNames() {
  const el = $("lostNames"), puestos = new Set(Object.values(state.match.players || {}));
  const lost = [...new Set(Object.values(state.match.players_lost || {}))].filter((x) => x && !puestos.has(x));
  el.hidden = !lost.length;
  if (!lost.length) return;
  el.innerHTML = `<span><b>Nombres por recolocar:</b> <span data-no-i18n>${lost.map(esc).join(", ")}</span>. <span>Al volver a analizar no se encontró a su jugador. Selecciónalo en el vídeo o en la tabla y pulsa «Nombre».</span></span><button class="btn sm">Descartar</button>`;
  el.querySelector("button").onclick = async () => {
    if (!confirm("¿Descartar estos nombres? No se podrán recuperar.")) return;
    try { await saveMatch({ players_lost: {} }); showLostNames(); } catch (e) { toast(`No se pudo guardar: ${e.message}`); }
  };
}

// ---------- eventos de UI ----------
function bindUI() {
  $("playBtn").onclick = () => (video.paused ? video.play() : video.pause());
  const setIcon = () => ($("playIcon").innerHTML = video.paused ? '<path d="M7 5v14l12-7z" fill="currentColor"/>' : '<path d="M6 5h4v14H6zM14 5h4v14h-4z" fill="currentColor"/>');
  video.addEventListener("play", setIcon); video.addEventListener("pause", setIcon);
  video.addEventListener("seeked", () => { state.frame = frameFromTime(video.currentTime); renderAll(true); });
  $("rateSelect").onchange = (e) => (video.playbackRate = +e.target.value);

  document.querySelectorAll("[data-toggle]").forEach((b) => (b.onclick = () => {
    const k = b.dataset.toggle; state.toggles[k] = !state.toggles[k]; b.classList.toggle("on", state.toggles[k]); b.setAttribute("aria-pressed", String(state.toggles[k])); renderAll(true);
  }));
  $("timeline").onkeydown = (e) => {                       // como cualquier barra: saltos grandes, principio y final
    const salto = { PageUp: -60, PageDown: 60 }[e.key];
    if (salto) seekFrame(state.frame + salto * state.fps); else if (e.key === "Home") seekFrame(0); else if (e.key === "End") seekFrame(state.n - 1); else return;
    e.preventDefault(); video.pause();
  };
  $("timeline").onclick = (e) => {
    const r = e.currentTarget.getBoundingClientRect(), pad = 8;
    seekFrame(Math.round(((e.clientX - r.left - pad) / (r.width - 2 * pad)) * (state.n - 1)));
  };
  overlay.onclick = (e) => {
    const r = overlay.getBoundingClientRect(), s = r.width / state.data.meta.width;
    const x = (e.clientX - r.left) / s, y = (e.clientY - r.top) / s;
    let best = null, bd = Infinity;
    for (const [ti, x1, y1, x2, y2] of state.data.boxes[state.frame] || []) {
      if (ti < 0) continue;                              // sin posición en el campo: no se puede seleccionar
      if (x >= x1 - 12 && x <= x2 + 12 && y >= y1 - 32 && y <= y2 + 12) {
        const dd = Math.hypot(x - (x1 + x2) / 2, y - (y1 + y2) / 2);
        if (dd < bd) { bd = dd; best = ti; }
      }
    }
    if (best != null) { if ($("idReview").open) video.pause(); select(best); }
    else if (video.paused) video.play();
    else video.pause();
  };
  minimap.onclick = (e) => {
    const r = minimap.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
    let best = null, bd = 14;
    for (const h of minimapHits) { const dd = Math.hypot(h.x - x, h.y - y); if (dd < bd) { bd = dd; best = h.i; } }
    if (best != null) select(best);
  };
  $("pClose").onclick = () => select(null);
  $("pGps").onclick = () => state.selected != null && $("gpsFile").click();
  $("gpsFile").onchange = async (e) => {
    const file = e.target.files[0]; e.target.value = "";
    if (!file) return;
    const t = state.data.tracks[state.selected];
    const who = state.match.players?.[t.label] || t.label;
    const start = (prompt("¿A qué hora empezó la grabación del vídeo? (hora del reloj, p. ej. 17:02:30)\nSi no la sabes, deja el campo vacío: la comparación será aproximada.", "") || "").trim();
    const box = $("gpsBox"); box.hidden = false; box.textContent = "Comparando con el GPS…";
    try {
      const r = await api(`/api/matches/${encodeURIComponent(state.id)}/gps`, { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ player: who, text: await file.text(), filename: file.name, start }) });
      box.innerHTML = `<b>Pizarra frente al GPS</b> · ${esc(who)}<br>${esc(r.text)}<div class="row"><button class="btn sm primary" type="button" id="gpsSend">Enviar el resultado (anónimo)</button><button class="btn sm ghost" type="button" id="gpsHide">Cerrar</button></div>`;
      $("gpsHide").onclick = () => (box.hidden = true);
      $("gpsSend").onclick = async () => {
        try { const s_ = await api("/api/report/send", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(r.result) }); if (s_.sent) toast("Resultado enviado. ¡Gracias!", 5000);
          else if (s_.mailto) { if (window.pywebview?.api?.open_external) window.pywebview.api.open_external(s_.mailto); else location.href = s_.mailto; toast("Se ha abierto el correo con el resultado: pulsa Enviar. ¡Gracias!", 8000); }
          else toast(`Resultado guardado en Descargas (${s_.file}). Envíalo al correo de contacto de Pizarra (README). ¡Gracias!`, 9000); }
        catch (err) { toast(`No se pudo enviar: ${err.message}`, 6000); }
      };
    } catch (err) { box.textContent = err.message; }
  };
  $("pFirstSeen").onclick = () => state.selected != null && seekFrame(state.data.tracks[state.selected].f0);

  // renombrar jugador
  $("pRename").onclick = () => {
    const t = state.data.tracks[state.selected];
    $("renameForm").hidden = false; $("pRename").hidden = true; $("pName").hidden = true;
    $("renameInput").value = state.match.players?.[t.label] || "";
    const taken = new Set(Object.entries(state.match.players || {}).filter(([l]) => l !== t.label).map(([, v]) => v));
    $("rosterList").innerHTML = (state.match.roster?.[t.team] || []).map(rosterLabel)
      .filter((v) => !taken.has(v)).map((v) => `<option value="${esc(v)}">`).join("");
    $("renameInput").placeholder = state.match.roster?.[t.team]?.length ? "Escribe dorsal o nombre y elige" : "Dorsal o nombre (ej.: 9 · Javi)";
    $("renameInput").focus();
  };
  const closeRename = () => { $("renameForm").hidden = true; $("pName").hidden = false; renderAll(true); };
  $("renameCancel").onclick = closeRename;
  $("renameForm").onsubmit = async (e) => {
    e.preventDefault();
    const t = state.data.tracks[state.selected];
    const players = { ...(state.match.players || {}) };
    let v = $("renameInput").value.trim();
    const hit = /^\d{1,2}$/.test(v) && (state.match.roster?.[t.team] || []).find((e) => e.num === +v);
    if (hit) v = rosterLabel(hit);                       // "9" basta si el 9 está en la plantilla
    const refs = { ...(state.match.players_ref || {}) };
    const dup = v && Object.entries(players).find(([l, n]) => l !== t.label && n === v);
    if (dup) { delete players[dup[0]]; delete refs[dup[0]]; }   // un nombre, un jugador: se mueve, no se duplica
    if (v) { players[t.label] = v; const r = refBox(state.selected); if (r) refs[t.label] = r; }
    else { delete players[t.label]; delete refs[t.label]; }
    try { await saveMatch({ players, players_ref: refs }); showLostNames(); toast(v ? `Guardado: ${t.label} → ${v}` : "Nombre quitado"); }
    catch (err) { toast(`No se pudo guardar: ${err.message}`); }
    closeRename();
  };

  // campo y formato del partido: el análisis usa estas medidas; si cambian, hay que volver a analizar
  const profForm = $("profForm");
  const sameProf = (a, b) => a && b && a.format === b.format && a.age_group === b.age_group
    && (a.line_color || "white") === (b.line_color || "white") && (a.layout || "own") === (b.layout || "own")
    && (a.centre_radius == null || b.centre_radius == null || Math.abs(a.centre_radius - b.centre_radius) < 0.01)   // sin poner = el del formato
    && Math.abs(a.length - b.length) < 0.01 && Math.abs(a.width - b.width) < 0.01;
  const fillProf = () => {
    const used = state.data?.meta?.profile || { format: "f11", age_group: "adult", length: 105, width: 68 };
    const p = state.match.profile || used;
    for (const k of ["format", "age_group", "length", "width"]) profForm.querySelector(`[name="${k}"]`).value = p[k] ?? "";
    profForm.querySelector('[name="line_color"]').value = p.line_color || "white";
    profForm.querySelector('[name="layout"]').value = p.layout || "own";
    profForm.querySelector('[name="centre_radius"]').value = p.centre_radius ?? "";
    const stale = state.match.profile && !sameProf(state.match.profile, used);
    $("profInfo").textContent = stale
      ? `El análisis actual se hizo con un campo de ${used.length} × ${used.width} m. Vuelve a analizar para aplicar el campo guardado.`
      : `Analizado con un campo de ${used.length} × ${used.width} m. Las medidas reales mejoran metros, velocidades, áreas y tiros.`;
    $("profReanalyze").hidden = !stale;
  };
  fillProf(); state.fillProf = fillProf;                // se vuelve a rellenar cuando llegan los datos
  profForm.onsubmit = async (e) => {
    e.preventDefault();
    const v = (k) => profForm.querySelector(`[name="${k}"]`).value;
    try { await saveMatch({ profile: { format: v("format"), age_group: v("age_group"), length: v("length"), width: v("width"), line_color: v("line_color"), layout: v("layout"), centre_radius: v("centre_radius") } }); fillProf(); toast("Campo guardado"); }
    catch (err) { toast(`No se pudo guardar: ${err.message}`); }
  };
  profForm.querySelector('[name="format"]').onchange = (e) => {
    const t = { f11: [105, 68, 9.15], f8: [68, 48, 6], f7: [60, 40, 6], sala: [40, 20, 3] }[e.target.value];
    profForm.querySelector('[name="length"]').value = t[0]; profForm.querySelector('[name="width"]').value = t[1];
    profForm.querySelector('[name="centre_radius"]').value = t[2];
  };
  $("profReanalyze").onclick = async () => {
    if (!confirm("Volver a analizar el partido completo con este campo. Tarda tanto como el análisis original. ¿Seguir?")) return;
    try { await api(`/api/matches/${encodeURIComponent(state.id)}/reanalyze`, { method: "POST" }); toast("En cola para volver a analizar"); location.href = "index.html"; }
    catch (err) { toast(`No se pudo: ${err.message}`); }
  };

  // contexto del partido (clasificación, racha, historial, notas): opcional, lo usa la narración
  const ctxForm = $("ctxForm");
  const fillCtx = () => {
    const c = state.match.context || {};
    const set = (root, name, v) => { const el = root.querySelector(`[name="${name}"]`); if (el) el.value = v ?? ""; };
    for (const k of ["competition", "round", "venue", "stakes"]) set(ctxForm, k, c[k]);
    for (const k of ["A", "B"]) {
      const fs = ctxForm.querySelector(`fieldset[data-team="${k}"]`), t = c.teams?.[k] || {};
      for (const f of ["position", "points", "played", "form", "note"]) set(fs, f, t[f]);
      set(fs, "goals_for", t.season?.goals_for); set(fs, "goals_against", t.season?.goals_against);
    }
    const h = ctxForm.querySelector(".ctx-h2h"), hh = c.head_to_head || {};
    for (const f of ["A_wins", "draws", "B_wins", "last"]) set(h, f, hh[f]);
    set(ctxForm, "notes", (c.notes || []).filter((n) => n.say !== false).map((n) => n.text).join("\n"));
    $("ctxInfo").textContent = c.source ? `Origen: ${c.source}` : "";
  };
  const readCtx = () => {
    const v = (root, name) => { const x = root.querySelector(`[name="${name}"]`)?.value.trim(); return x === "" ? null : x; };
    const teams = {};
    for (const k of ["A", "B"]) {
      const fs = ctxForm.querySelector(`fieldset[data-team="${k}"]`);
      teams[k] = { position: v(fs, "position"), points: v(fs, "points"), played: v(fs, "played"), form: v(fs, "form"),
        note: v(fs, "note"), season: { goals_for: v(fs, "goals_for"), goals_against: v(fs, "goals_against") } };
    }
    const h = ctxForm.querySelector(".ctx-h2h");
    return {
      competition: v(ctxForm, "competition"), round: v(ctxForm, "round"), venue: v(ctxForm, "venue"), stakes: v(ctxForm, "stakes"),
      teams, head_to_head: { A_wins: v(h, "A_wins"), draws: v(h, "draws"), B_wins: v(h, "B_wins"), last: v(h, "last") },
      players: state.match.context?.players || {},
      notes: (v(ctxForm, "notes") || "").split("\n").map((t) => t.trim()).filter(Boolean).map((text) => ({ text, say: true })),
      source: state.match.context?.source && state.match.context.source !== "manual" ? `${state.match.context.source} + manual` : "manual",
    };
  };
  const mergeCtx = (a, b) => {
    const out = { ...(a || {}) };
    for (const [k, val] of Object.entries(b || {})) {
      if (val && typeof val === "object" && !Array.isArray(val) && out[k] && typeof out[k] === "object") out[k] = mergeCtx(out[k], val);
      else if (val !== null && val !== "" && !(Array.isArray(val) && !val.length)) out[k] = val;
    }
    return out;
  };
  fillCtx();
  ctxForm.onsubmit = async (e) => {
    e.preventDefault();
    try { await saveMatch({ context: readCtx() }); fillCtx(); toast("Contexto guardado. Regenera la narración para oírlo."); }
    catch (err) { toast(`No se pudo guardar: ${err.message}`); }
  };
  $("ctxFile").onchange = async (e) => {
    const f = e.target.files?.[0]; if (!f) return;
    try {
      const imported = JSON.parse(await f.text());
      await saveMatch({ context: mergeCtx(state.match.context || {}, { ...imported, source: imported.source || "fichero" }) });
      fillCtx(); toast("Contexto importado y validado");
    } catch (err) { toast(`Fichero no válido: ${err.message}`); }
    e.target.value = "";
  };

  // plantilla
  const closeRoster = () => { $("rosterForm").hidden = true; $("rosterOpen").hidden = false; };
  $("rosterOpen").onclick = () => {
    $("rosterA").value = rosterText(state.match.roster?.A); $("rosterB").value = rosterText(state.match.roster?.B);
    $("rosterForm").hidden = false; $("rosterOpen").hidden = true; $("rosterA").focus();
  };
  $("rosterCancel").onclick = closeRoster;
  $("rosterForm").onsubmit = async (e) => {
    e.preventDefault();
    const roster = { A: parseRoster($("rosterA").value), B: parseRoster($("rosterB").value) };
    try {
      await saveMatch({ roster });
      toast(`Plantilla guardada: ${roster.A.length} + ${roster.B.length} jugadores`);
      closeRoster(); drawRosterInfo();
    } catch (err) { toast(`No se pudo guardar: ${err.message}`); }
  };

  $("askForm").onsubmit = (e) => { e.preventDefault(); const q = $("askInput").value.trim(); if (q) askMatch(q); };
  $("tab-phases").addEventListener("click", (e) => {
    const ex = e.target.closest("[data-ask]"); if (ex) { askMatch(ex.dataset.ask); return; }
    const k = e.target.closest("[data-q]");
    if (k) { const f = JSON.parse(k.dataset.q); state.phFilter = { ...defaultPhaseFilter(), ...f, tipos: f.tipos }; state.phTranslator = null; drawPhases(); return; }
    const row = e.target.closest(".moment.ph"); if (row) { seekFrame(Math.max(0, +row.dataset.f - Math.round(2 * state.fps))); video.play(); }
  });
  document.querySelectorAll(".tab").forEach((b) => (b.onclick = () => {
    document.querySelectorAll(".tab").forEach((x) => { x.classList.toggle("active", x === b); x.setAttribute("aria-selected", x === b); });
    activeTab = b.dataset.tab;
    document.querySelectorAll(".tab-panel").forEach((p) => (p.hidden = p.id !== `tab-${activeTab}`));
    renderAll(true);
    renderMomentsTab();
  }));
  document.querySelectorAll("[data-scope]").forEach((b) => (b.onclick = () => {
    document.querySelectorAll("[data-scope]").forEach((x) => x.classList.toggle("active", x === b));
    state.scope = b.dataset.scope; renderAll(true);
  }));
  document.querySelectorAll("[data-filter]").forEach((b) => (b.onclick = () => {
    document.querySelectorAll("[data-filter]").forEach((x) => x.classList.toggle("active", x === b));
    state.filter = b.dataset.filter; renderAll(true);
  }));
  // momentos
  $("momTeam").onclick = (e) => { const b = e.target.closest("[data-mteam]"); if (!b) return; state.mom.team = b.dataset.mteam; state.mom.type = null; setupMoments(); drawMoments(); };
  document.querySelectorAll("[data-kind]").forEach((b) => (b.onclick = () => {
    document.querySelectorAll("[data-kind]").forEach((x) => x.classList.toggle("active", x === b));
    state.mom.kind = b.dataset.kind; state.mom.type = null; drawMoments();
  }));
  $("momTypes").onclick = (e) => { const b = e.target.closest("[data-mtype]"); if (!b) return; state.mom.type = state.mom.type === b.dataset.mtype ? null : b.dataset.mtype; drawMoments(); };
  $("momList").onclick = async (e) => {
    if (e.target.closest("#momAll")) { state.mom.showAll = true; drawMoments(); return; }
    const row = e.target.closest("[data-mid]"); if (!row) return;
    const m = state.data.moments.find((x) => x.id === row.dataset.mid);
    const fbBtn = e.target.closest("[data-fb]");
    if (fbBtn) {
      const feedback = { ...(state.match.feedback || {}) };
      feedback[m.id] = feedback[m.id] === fbBtn.dataset.fb ? undefined : fbBtn.dataset.fb;
      if (!feedback[m.id]) delete feedback[m.id];
      try { await saveMatch({ feedback }); } catch (err) { toast(`No se pudo guardar: ${err.message}`); }
      drawMoments(); renderAll(true);
      return;
    }
    state.mom.active = m.id;
    const i = m.players.length ? labelIndex().get(m.players[0]) : undefined;
    if (i !== undefined) state.selected = i;
    video.pause();
    seekFrame(m.start - Math.round(state.fps));
    drawMoments();
  };
  $("eventsList").onclick = (e) => { const el = e.target.closest(".event"); if (el) seekFrame(+el.dataset.frame - Math.round(state.fps)); };
  document.querySelectorAll("#playersTable th").forEach((th) => { th.tabIndex = 0; th.dataset.pulsa = ""; });
  $("playersTable").onclick = (e) => {
    const th = e.target.closest("th");
    if (th) { const k = th.dataset.sort; state.sort = { key: k, dir: state.sort.key === k ? -state.sort.dir : k === "label" ? 1 : -1 };
      document.querySelectorAll("#playersTable th").forEach((x) => (x === th ? x.setAttribute("aria-sort", state.sort.dir > 0 ? "ascending" : "descending") : x.removeAttribute("aria-sort"))); return renderAll(true); }
    const tr = e.target.closest("tr[data-i]"); if (tr) select(+tr.dataset.i);
  };
  document.querySelectorAll("[data-export]").forEach((b) => (b.onclick = () => exportData(b.dataset.export)));
  window.addEventListener("keydown", (e) => {
    if ($("passReview").open || e.target.matches("input, select, textarea")) return;
    if (e.code === "Space" && e.target.closest("button, a, summary, [data-pulsa]")) return;   // con un botón elegido, la barra lo pulsa
    if (e.code === "Space") { e.preventDefault(); video.paused ? video.play() : video.pause(); }
    else if (e.code === "ArrowRight") { e.preventDefault(); video.pause(); seekFrame(state.frame + (e.shiftKey ? state.fps : 1)); }
    else if (e.code === "ArrowLeft") { e.preventDefault(); video.pause(); seekFrame(state.frame - (e.shiftKey ? state.fps : 1)); }
    else if (e.code === "Escape") select(null);
  });
  new ResizeObserver(() => renderAll(true)).observe(document.body);
}

(async function init() {
  if (!state.id) { location.href = "index.html"; return; }
  try {
    state.match = await api(`/api/matches/${encodeURIComponent(state.id)}`);
  } catch (e) { noAbre(e); return; }
  const A = teamInfo(state.match, "A"), B = teamInfo(state.match, "B");
  renderTopbar("match", [{ text: "Partidos", href: "index.html" }, { text: `${A.name} – ${B.name}` }]);
  matchNav(state.id, "partido");
  applyTeams();
  if (state.match.status !== "ready") {
    // si ya había un análisis anterior (se está volviendo a analizar), se muestra con un aviso
    const prev = await fetch(`data/${encodeURIComponent(state.id)}.json`, { method: "HEAD" }).then((r) => r.ok).catch(() => false);
    if (!prev || state.match.status === "error") {
      if (state.match.status === "error") {
        document.querySelector(".layout").innerHTML = `<div class="card" style="padding:24px"><p style="margin:0 0 14px"><b>Este partido no tiene datos.</b> ${esc(state.match.error || "El análisis no terminó.")}</p>
          ${state.match.needs_calibration ? `<a class="btn primary" href="calibrar.html?id=${encodeURIComponent(state.id)}">Calibrar campo</a> ` : ""}<a class="btn" href="index.html">Volver a la biblioteca</a></div>`;
        return;
      }
      document.querySelector(".layout").innerHTML = `<div class="card" style="padding:24px">Este partido todavía se está analizando (${fmt(100 * (state.match.progress || 0))} %). <a href="index.html">Volver a la biblioteca</a></div>`;
      return;
    }
    const note = document.createElement("div");
    note.className = "calib-warn";
    note.innerHTML = `<span><b>Se está volviendo a analizar este partido</b> (${fmt(100 * (state.match.progress || 0))} %). Mientras tanto ves el análisis anterior.</span>`;
    document.querySelector(".layout").before(note);
  }
  bindUI();
  state.data = applyTrackRoles(expandTracks(await api(`data/${encodeURIComponent(state.id)}.json`)), state.match);
  setPitchProfile(state.data.meta.profile || state.match.profile);   // medidas del campo de este partido
  showCifrasWarning();
  showCalibWarning(state.data.meta.calibration_check);
  if (teamsDoubtful(state.data.meta, state.match)) { $("teamsWarn").innerHTML = `<span>${teamsNote(state.id)}</span>`; $("teamsWarn").hidden = false; }
  else if (kitsAlike(state.data.meta, state.match)) { $("teamsWarn").innerHTML = `<span>${kitsAlikeNote(state.id)}</span>`; $("teamsWarn").hidden = false; }
  showReviewCard(); showLostNames();
  for (const k of ["distance", "mpm", "hi", "top", "passes"]) {        // cifras por jugador: en pruebas
    const th = document.querySelector(`#playersTable th[data-sort="${k}"]`);
    if (th && !th.querySelector(".beta-tag")) th.insertAdjacentHTML("beforeend", betaTag("player", state.data.meta));
  }
  state.fillProf?.();
  minimap.style.aspectRatio = PITCH.L+" / "+PITCH.W;
  state.rawBoxes = state.data.boxes.slice();
  $("liveEstimates").onchange = drawMinimap;
  state.quality = montarCobertura(state, video, seekFrame, mmss);
  const cuaderno = await Notas.cargar([state.match]).catch((e) => { toast(`No se pudo leer el cuaderno: ${e.message}`, 6000); return null; });
  const votos = (cuaderno && (cuaderno.reviews[state.id] ||= {})) || {};
  if (Coach.votosRecolocados(votos, passSamples(state.data).map((p) => ({ key: p.key, frame: p.e.frame })), 0.5 * state.data.meta.fps))
    Notas.guardar({ reviews: { [state.id]: votos } });
  const recontar = () => { Coach.aplicarRevision(state.data, cuaderno, state.id); $("reviewedNote").textContent = Coach.textoRevision(state.data.revision); };
  recontar();
  setupPassReview(state, video, nameAt, mmss, votos, () => { recontar(); state.refreshReview?.(); renderAll(true); });
  const {boxes,tracks,meta}=state.data;
  state.liveIndex=new Map(tracks.map((t,i)=>[t,i]));
  state.continuity=continuidad(boxes,tracks,meta.fps);
  fillBoxGaps(boxes); // Solo recuadros sin posición de campo.
  for(const [f,row] of state.continuity.extra) boxes[f]=[...(boxes[f]||[]),...row];
  initFixes();
  // Con cámara que se mueve o que solo ve medio campo, un jugador que sale de plano vuelve con otro identificador:
  // las cifras por equipo son fiables, las de cada identificador no. Se adapta la interfaz.
  state.unstable = state.data.tracks.length > 80;
  // con nombres de la alineación oficial (t.pname), las etiquetas se enseñan (solo las que tienen nombre)
  state.named = state.data.tracks.some((t) => t.pname);
  if (state.unstable && !state.named) {
    state.toggles.labels = false;
    const chip = document.querySelector('[data-toggle="labels"]');
    if (chip) { chip.classList.remove("on"); chip.setAttribute("aria-pressed", "false"); }
  }
  state.fps = state.data.meta.fps; state.n = state.data.meta.frames;
  video.src = `data/${encodeURIComponent(state.id)}.mp4`;
  await new Promise((res) => video.addEventListener("loadeddata", res, { once: true }));
  $("loading").hidden = true;
  setupCalibrationReview();
  setupIdentityReview();
  drawExportMeta();
  setupMoments();
  setupVoice();
  setupTramos();
  renderAll(true);
  // enlace directo desde el informe («(?)»): ?j=<etiqueta> selecciona ese jugador y salta a su primera aparición
  const j = qs("j");
  if (j) {
    const i = state.data.tracks.findIndex((t) => t.label === j);
    if (i >= 0) {
      const track=state.data.tracks[i];
      select(i);
      let frame=track.f0 || 0;
      if (qs("review")==="1") {
        video.pause();
        $("idReview").open=true;
        const segment=track.pseg?.find(s=>s[2] && s[2]!==track.pname && s[3]);
        if (segment) frame+=segment[0];
        const detected=state.rawBoxes.findIndex((a,f)=>f>=frame && a?.some(b=>b[0]===i));
        if (detected>=0) frame=detected;
      }
      seekFrame(frame);
    }
  }
  // enlace a un momento (jugadas clave del informe): ?t=<segundos del vídeo>
  const ts = Number(qs("t"));
  if (!j && qs("t") != null && Number.isFinite(ts)) seekFrame(Math.max(0, Math.min(state.n - 1, Math.round(ts * state.fps))));
  loop();
})().catch((e) => { if (state.data) throw e; noAbre(e); });      // con los datos ya puestos, un fallo suelto no borra la página

// ---------- correcciones de 1 minuto: «¿es el mismo jugador?» ----------
// Un jugador que se pierde un momento vuelve con otra etiqueta. Se proponen las parejas dudosas (mismo equipo, una
// acaba y otra empieza cerca, poco después) y el entrenador dice sí o no mirando los dos recuadros. «Sí» les pone el
// mismo nombre (con recuadro de referencia, así sobrevive a un nuevo análisis) y la tabla junta sus tramos.
function fixCandidates() {
  const d = state.data, fps = state.fps || 25, P = state.match.players || {}, no = new Set(state.match.fix_no || []);
  const info = [];
  d.tracks.forEach((t, i) => {
    if (!["A", "B"].includes(t.team) || t.role === "referee" || !t.x) return;
    let a = -1, b = -1;
    for (let k = 0; k < t.x.length; k++) if (t.x[k] != null) { if (a < 0) a = k; b = k; }
    if (a < 0 || b - a < fps) return;                                  // al menos 1 s con posición
    info.push({ i, t, s: t.f0 + a, e: t.f0 + b, ps: [t.x[a], t.y[a]], pe: [t.x[b], t.y[b]] });
  });
  const pairs = [];
  for (const u of info) for (const w of info) {
    if (u === w || u.t.team !== w.t.team) continue;
    const gap = (w.s - u.e) / fps;
    if (gap <= 0 || gap > 4) continue;
    const dist = Math.hypot(w.ps[0] - u.pe[0], w.ps[1] - u.pe[1]);
    if (dist > 2 + 7 * gap) continue;
    const na = P[u.t.label], nb = P[w.t.label];
    if (na && nb) continue;                                            // ya tienen nombre los dos
    if (no.has(`${u.t.label}|${w.t.label}`)) continue;
    pairs.push({ u, w, score: dist + 2 * gap });
  }
  pairs.sort((x, y) => x.score - y.score);
  const usedU = new Set(), usedW = new Set(), out = [];
  for (const p of pairs) {
    if (usedU.has(p.u.i) || usedW.has(p.w.i)) continue;
    usedU.add(p.u.i); usedW.add(p.w.i); out.push(p);
    if (out.length >= 12) break;
  }
  return out;
}

function boxOf(i, f) {
  const B = state.data.boxes;
  for (let d = 0; d < 30; d++) for (const g of d ? [f - d, f + d] : [f]) {
    const b = (B[g] || []).find((x) => x[0] === i);
    if (b) return [g, ...b.slice(1, 5).map((v) => Math.round(v))];
  }
  return null;
}

let fixVideo = null;
function drawCrop(canvas, ref) {
  return new Promise((resolve) => {
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = "#000"; ctx.fillRect(0, 0, canvas.width, canvas.height);
    if (!ref) return resolve();
    if (!fixVideo) { fixVideo = document.createElement("video"); fixVideo.muted = true; fixVideo.preload = "auto"; fixVideo.src = video.currentSrc || video.src; }
    const [f, x1, y1, x2, y2] = ref;
    const go = () => {
      const w = x2 - x1, h = y2 - y1, pad = 0.35;
      const cx = (x1 + x2) / 2, cy = (y1 + y2) / 2, H = Math.max(h * (1 + 2 * pad), 140), W = Math.max(w * (1 + 2 * pad), H * canvas.width / canvas.height);
      const sh = W * canvas.height / canvas.width;
      try { ctx.drawImage(fixVideo, cx - W / 2, cy - sh / 2, W, sh, 0, 0, canvas.width, canvas.height); } catch { /* */ }
      // marco amarillo: el jugador por el que se pregunta (con cámara lejana entran varios en el recorte)
      const k = canvas.width / W, ox = cx - W / 2, oy = cy - sh / 2;
      ctx.strokeStyle = "#facc15"; ctx.lineWidth = 3;
      ctx.strokeRect((x1 - ox) * k - 3, (y1 - oy) * k - 3, w * k + 6, h * k + 6);
      resolve();
    };
    const seek = () => { fixVideo.addEventListener("seeked", go, { once: true }); fixVideo.currentTime = (f + 0.5) / (state.fps || 25); };
    if (fixVideo.readyState >= 1) seek(); else fixVideo.addEventListener("loadedmetadata", seek, { once: true });
  });
}

function initFixes() {
  const open = $("fixOpen"), box = $("fixBox");
  if (!open || !box) return;
  let list = fixCandidates(), k = 0;
  const label = () => { open.hidden = !list.length || !box.hidden; open.textContent = `Correcciones de 1 minuto (${list.length})`; };
  label();
  const show = async () => {
    if (k >= list.length) { box.hidden = true; list = fixCandidates(); k = 0; label(); toast("¡Hecho! Gracias: la tabla de jugadores ya junta los tramos confirmados."); return; }
    const { u, w } = list[k];
    $("fixCount").textContent = `${k + 1} de ${list.length}`;
    const fmtT = (f) => { const s = Math.floor(f / (state.fps || 25)); return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`; };
    $("fixCapA").textContent = `${nameOf(u.t)} · hasta ${fmtT(u.e)}`;
    $("fixCapB").textContent = `${nameOf(w.t)} · desde ${fmtT(w.s)}`;
    const h = list[k].hint;
    $("fixHint").textContent = h == null ? "" : h >= 0.7 ? "Pizarra cree que sí (decide tú)" : h <= 0.3 ? "Pizarra cree que no (decide tú)" : "Pizarra no está segura";
    const rf = refsOf(list[k]);                                // el recuadro justo al perderse suele salir cortado
    await drawCrop($("fixA"), rf.a);
    await drawCrop($("fixB"), rf.b);
  };
  // pista de parecido (SigLIP + color, analytics/fixhint.py): primero las parejas más claras y la opinión de Pizarra
  const m0 = () => Math.round((state.fps || 25) * 0.4);
  const refsOf = (p) => ({ a: boxOf(p.u.i, Math.max(p.u.s, p.u.e - m0())), b: boxOf(p.w.i, Math.min(p.w.e, p.w.s + m0())) });
  const hint = async () => {
    try {
      const r = await api(`/api/matches/${encodeURIComponent(state.id)}/fixhint`, { method: "POST",
        headers: { "Content-Type": "application/json" }, body: JSON.stringify({ pairs: list.map(refsOf) }) });
      list.forEach((p, i) => (p.hint = r.scores?.[i] ?? null));
      list.sort((x, y) => (y.hint ?? 0.5) - (x.hint ?? 0.5));
    } catch { /* sin pista: el orden por posición sirve */ }
  };
  open.onclick = async () => {
    box.hidden = false; open.hidden = true; k = 0;
    $("fixCount").textContent = "Preparando…"; $("fixHint").textContent = "";
    await hint(); show();
  };
  $("fixClose").onclick = () => { box.hidden = true; label(); };
  $("fixSkip").onclick = () => { k++; show(); };
  $("fixNo").onclick = async () => {
    const { u, w } = list[k], par = `${u.t.label}|${w.t.label}`, rf = refsOf(list[k]);
    // con los dos recuadros, la respuesta vale también después de volver a analizar
    const ref = { ...(state.match.fix_no_ref || {}) }; if (rf.a && rf.b) ref[par] = [rf.a, rf.b];
    try { await saveMatch({ fix_no: [...(state.match.fix_no || []), par], fix_no_ref: ref }); k++; show(); }
    catch (err) { toast(`No se pudo guardar: ${err.message}`); }
  };
  $("fixYes").onclick = async () => {
    const { u, w } = list[k];
    const players = { ...(state.match.players || {}) }, refs = { ...(state.match.players_ref || {}) };
    const name = players[u.t.label] || players[w.t.label] || nombreGlobal(u.t) || nombreGlobal(w.t) || `Jugador ${u.t.label}`;
    for (const [t, i, f] of [[u.t, u.i, u.e], [w.t, w.i, w.s]]) {
      players[t.label] = name;
      const r = boxOf(i, f); if (r) refs[t.label] = r;
    }
    try { await saveMatch({ players, players_ref: refs }); renderAll(true); }
    catch (err) { toast(`No se pudo guardar: ${err.message}`); }
    k++; show();
  };
}
