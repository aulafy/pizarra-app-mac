// Propuestas locales para revisar. Nunca extender una pista por su ID solamente.
function proponerContinuidad(anchor, boxes, tracks, fps, rows, info={}) {
  info.occlusion=false;
  // Los pies pueden estar separados aunque el torso de uno tape al otro.
  function obstructed(frame,id,[x,y,u,v]) {
    const area=(u-x)*(v-y);
    for(const [other,a,b,c,d] of frame) {
      if(other===id || c<=x || a>=u || d<=y || b>=v) continue;
      const smaller=Math.min(area,(c-a)*(d-b));
      if(smaller>0 && (Math.min(u,c)-Math.max(x,a))*(Math.min(v,d)-Math.max(y,b))>=.45*smaller) {
        info.occlusion=true;
        return true;
      }
    }
    return false;
  }
  const result=[];
  if (!anchor.manual || !(fps>0)) return result;
  const geometry=([x,y,u,v])=>[(x+u)/2,v,v-y];
  // Un dibujo puede coincidir con una detección que aún existe en el origen.
  // Evitar saltar a otra pista en el primer paso.
  const [x0,y0,h0]=geometry(anchor.box);
  const local=(boxes[anchor.focus] || []).filter(b=>{
    const [x,y]=geometry(b.slice(1));
    return Math.hypot(x-x0,y-y0)<.52*h0;
  });
  if (local.length>1) { info.occlusion=true; return []; }
  const source=anchor.track ?? local[0]?.[0] ?? null;
  if (obstructed(boxes[anchor.focus] || [],source,anchor.box)) return [];
  for (const dir of [-1,1]) {
    let last=anchor.focus, prev=geometry(anchor.box), track=source;
    const points=[];
    for (let k=1;k<=Math.round(2*fps);k++) {
      const f=anchor.focus+dir*k;
      if (!boxes[f] || Math.abs(f-last)>Math.max(1,Math.ceil(fps*.12))) break;
      if (rows.some(r=>r.start<=f && f<=r.end &&
        (r.display===anchor.display || (track!==null && r.track===track)))) break;
      if (!boxes[f].length) continue; // fotogramas sin muestreo
      const nearby=boxes[f].filter(b=>{
        const [x,y,h]=geometry(b.slice(1));
        return h>0 && Math.hypot(x-prev[0],y-prev[1])<.52*prev[2];
      });
      // Incluso un rival cercano puede ocultar un intercambio de identidades.
      if (nearby.length>1) info.occlusion=true;
      if (nearby.length!==1) break;
      const [id,...coords]=nearby[0], player=tracks[id];
      if (!player || player.role!=="player" || player.team!==anchor.display[0] ||
          (track!==null && id!==track) || boxes[f].filter(b=>b[0]===id).length!==1 ||
          rows.some(r=>r.track===id && r.start<=f && f<=r.end)) break;
      const box=coords.slice(0,4), pos=geometry(box);
      if (obstructed(boxes[f],id,box)) break;
      if (Math.hypot(pos[0]-prev[0],pos[1]-prev[1])>.28*prev[2] ||
          Math.abs(pos[2]-prev[2])>.25*prev[2]) break;
      track=id;
      last=f;
      prev=pos;
      points.push({focus:f,box});
    }
    if (points.length<3 || Math.abs(last-anchor.focus)<fps*.3) continue;
    const first=points[0].focus;
    result.push({track,start:Math.min(first,last),end:Math.max(first,last),
      ...points.at(-1),original:tracks[track].label,display:anchor.display,decision:0});
  }
  if (result.length===2 && result[0].track!==result[1].track) return [];
  return result;
}
if (typeof module!=="undefined") module.exports=proponerContinuidad;

// Correspondencia mutua en dos imágenes. Se ignoran identificadores y equipos
// durante la búsqueda para que no oculten alternativas visualmente cercanas.
function buscarReaparicion(box, before, after, seconds, history, future, step, visual=false) {
  if (!(seconds>=.3 && seconds<=4)) return null;
  const point=([x,y,u,v])=>[(x+u)/2,v,v-y];
  function cost(a,b) {
    const [x,y,h]=point(a),[u,v,k]=point(b);
    if (!(h>0 && k>0)) return Infinity;
    return Math.hypot((x-u)/h,(y-v)/h,2*Math.log(k/h));
  }
  function unique(origin, candidates) {
    const ranked=candidates.map(b=>({b,d:cost(origin,b.slice(1,5))})).sort((a,b)=>a.d-b.d);
    const first=ranked[0];
    if (!first || first.d>(visual?1.35:Math.min(.85,.35+.32*seconds)) ||
        (ranked[1] && ranked[1].d<first.d*(visual?1.35:1.6)+.45)) return null;
    return first.b;
  }
  const target=unique(box,after);
  if (!target) return null;
  const anchor=[null,...box];
  const alternatives=before.filter(b=>!box.every((v,i)=>v===b[i+1]));
  const dest=target.slice(1,5);
  if (unique(dest,[anchor,...alternatives])!==anchor) return null;
  const past=unique(box,history), next=unique(dest,future);
  if (!past || !next || !(step>0)) return null;
  function predicts(start,previous,goal){
    const [x,y,h]=point(start),[a,b]=point(previous.slice(1,5)),[u,v]=point(goal);
    const scale=Math.min(1.25,seconds)/step;
    return Math.hypot(x+(x-a)*scale-u,y+(y-b)*scale-v)<h*(visual ? .85 : .55);
  }
  return predicts(box,past,dest) && predicts(dest,next,box) ? target : null;
}
if (typeof module!=="undefined") module.exports.buscarReaparicion=buscarReaparicion;

// El visor limita el horizonte y devuelve un solo fotograma pendiente.
function proponerReaparicion(anchor,boxes,tracks,fps,seconds,visual=false) {
  if (!anchor.manual || ![1,2].includes(seconds) || !(fps>0)) return null;
  const f=anchor.focus;
  const sample=frame=>[frame,frame-1,frame+1].find(i=>boxes[i]?.length);
  const target=sample(f+Math.round(fps*seconds));
  if (target===undefined || target<=f) return null;
  const step=Math.round(.32*fps);
  const start=[step,step-1,step+1].find(n=>n>0 && boxes[f-n]?.length && boxes[target+n]?.length);
  if (!start) return null;
  const found=buscarReaparicion(anchor.box,boxes[f]||[],boxes[target],(target-f)/fps,
    boxes[f-start],boxes[target+start],start/fps,visual);
  if (!found) return null;
  const [track,...coords]=found, player=tracks[track];
  if (!player || player.role!=="player" || player.team!==anchor.display[0] ||
      boxes[target].filter(b=>b[0]===track).length!==1) return null;
  return {track,sourceFocus:f,start:target,end:target,focus:target,original:player.label,
    display:anchor.display,box:coords.slice(0,4),decision:0};
}
if (typeof module!=="undefined") module.exports.proponerReaparicion=proponerReaparicion;

// Dos bandas interiores de la equipación, sin cabeza ni fondo exterior.
function firmaEquipacion(rgb) {
  if (rgb?.length!==288) return null;
  const signature=[];
  for(const [top,end] of [[2,5],[5,7]]) {
    for(let channel=0;channel<3;channel++){
      const values=[];
      for(let y=top;y<end;y++) for(let x=2;x<6;x++) values.push(rgb[(y*8+x)*3+channel]);
      values.sort((a,b)=>a-b);
      signature.push(values[values.length/2]);
    }
  }
  return signature;
}
function coincideEquipacion(a,b) {
  const x=firmaEquipacion(a),y=firmaEquipacion(b);
  return !!(x && y && Math.hypot(...x.map((v,i)=>v-y[i]))<42);
}
if(typeof module!=="undefined") module.exports.coincideEquipacion=coincideEquipacion;

// Solo contexto visual. No prolonga la etiqueta ni escribe en la revisión.
function muestrasCercanas(row,boxes,tracks,fps,rows) {
  if (!row || row.track==null || row.sourceFocus==null) return [];
  const spans=proponerContinuidad({...row,manual:true},boxes,tracks,fps,rows);
  const items=[];
  for(const span of spans) {
    const dir=Math.sign(span.focus-row.focus);
    const count=Math.min(spans.length===2?2:4,Math.max(1,Math.round(Math.abs(span.focus-row.focus)/(.5*fps))));
    const samples=[];
    for(let f=span.start;f<=span.end;f++){
      const box=boxes[f]?.find(b=>b[0]===row.track);
      if(box) samples.push({focus:f,box:box.slice(1,5),track:row.track,display:row.display});
    }
    if(dir<0) samples.reverse();
    for(let i=1;i<=count;i++){
      const item=samples[Math.ceil(i*samples.length/count)-1];
      if(item && !items.includes(item)) items.push(item);
    }
  }
  return items.sort((a,b)=>a.focus-b.focus);
}
if(typeof module!=="undefined") module.exports.muestrasCercanas=muestrasCercanas;

// Mide detalle central en la camiseta, sin inferir un número ni cambiar la identidad.
function detalleCamiseta(rgba) {
  if (rgba?.length!==24*24*4) return 0;
  const lum=[];
  for(let i=0;i<rgba.length;i+=4) lum.push((rgba[i]*3+rgba[i+1]*6+rgba[i+2])/10);
  const median=lum.slice().sort((a,b)=>a-b)[288];
  let edges=0,ink=0,margin=0;
  for(let y=2;y<22;y++) for(let x=2;x<22;x++) {
    const i=y*24+x;
    const delta=Math.abs(lum[i]-median);
    if(x<5 || x>=19 || y<4 || y>=20) {
      margin+=delta;
      continue;
    }
    if(delta>42) ink++;
    edges+=Math.abs(lum[i-1]-lum[i+1])+Math.abs(lum[i-24]-lum[i+24]);
  }
  if(ink<10 || ink>115) return 0;
  return Math.max(0,edges/224-margin/176);
}
if(typeof module!=="undefined") module.exports.detalleCamiseta=detalleCamiseta;
