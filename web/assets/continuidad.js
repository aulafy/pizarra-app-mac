// Cajas [índice, x1, y1, x2, y2, ...]. Nunca modificar las observaciones.
function continuidad(boxes, tracks, fps) {
  const x=b=>(b[1]+b[3])/2, h=b=>b[4]-b[2];
  const ends=new Map(), starts=new Map(), links=[], extra=new Map();
  const max=Math.max(3,Math.round(fps*.32));
  const dist=(a,b)=>Math.hypot(x(a)-x(b),a[4]-b[4])/Math.min(h(a),h(b));
  const similar=(a,b)=>Math.min(h(a),h(b))>.68*Math.max(h(a),h(b));
  const risk=new Map();
  function flag(f,id){
    for(let g=f;g<Math.min(boxes.length,f+Math.ceil(.25*fps));g++){
      if(!risk.has(g)) risk.set(g,new Set());
      risk.get(g).add(id);
    }
  }
  for(let f=0;f<boxes.length;f++){
    const row=boxes[f]||[];
    for(let r=0;r<row.length;r++){
      const b=row[r];
      const id=b[0], prev=ends.get(id);
      if(id<0 || !tracks[id] || !(h(b)>0)) continue;
      for(let j=0;j<r;j++){
        const a=row[j];
        if(a[0]>=0 && tracks[a[0]]?.team===tracks[id].team && dist(a,b)<.31){
          flag(f,id);
          flag(f,a[0]);
        }
      }
      if(prev && f-prev.f>max) flag(f,id);
      if(!prev) starts.set(id,{f,b});
      else {
        const a=prev.b, gap=f-prev.f;
        if(!prev.before && prev.f===starts.get(id).f) starts.get(id).next={f,b};
        if(gap>1 && gap<=max && similar(a,b) && dist(a,b)<.22+3*gap/fps){
          const fill=[];
          for(let g=prev.f+1;g<f;g++){
            const mid=b.map((v,k)=>k>=1&&k<=4?a[k]+(v-a[k])*(g-prev.f)/gap:v);
            if(gap>3 && (boxes[g]||[]).some(c=>c[0]!==id && dist(c,mid)<.24)) break;
            fill.push([g,mid]);
          }
          if(fill.length===gap-1) for(const [g,mid] of fill){
            if(!extra.has(g)) extra.set(g,[]);
            extra.get(g).push(mid);
          }
        }
      }
      ends.set(id,{f,b,before:prev && {f:prev.f,b:prev.b}});
    }
  }
  // Extrapolar en ambos sentidos. Cada extremo debe tener un único candidato.
  const predict=(p,q,g)=>[p.b[0],...p.b.slice(1,5).map((v,i)=>v+(v-q.b[i+1])*(g-p.f)/(p.f-q.f))];
  const candidates=[], outgoing=new Map(), incoming=new Map();
  const ordered=[...ends].sort((a,b)=>a[1].f-b[1].f);
  let left=0;
  for(const [j,s] of starts){
    while(left<ordered.length && ordered[left][1].f<s.f-fps*.8) left++;
    if(!s.next || s.next.f-s.f>max) continue;
    for(let n=left;n<ordered.length;n++){
      const [i,e]=ordered[n];
      if(e.f>=s.f) break;
      if(!e.before || e.f-e.before.f>max || !tracks[i].team ||
         tracks[i].team!==tracks[j].team || tracks[i].role!==tracks[j].role ||
         !similar(e.b,s.b)) continue;
      const gap=s.f-e.f;
      const err=Math.max(dist(predict(e,e.before,s.f),s.b),dist(predict(s,s.next,e.f),e.b));
      if(!(err<.55+gap/fps) || dist(e.b,s.b)>.3+4*gap/fps) continue;
      candidates.push({i,j,frame:s.f,gap,err});
      outgoing.set(i,(outgoing.get(i)||0)+1);
      incoming.set(j,(incoming.get(j)||0)+1);
    }
  }
  const alias=new Map();
  for(const c of candidates){
    const {i,j,err,gap}=c;
    if(outgoing.get(i)!==1 || incoming.get(j)!==1 || err>.32+.5*gap/fps) continue;
    alias.set(j,alias.get(i)??i);
    links.push(c);
  }
  return {extra,alias,links,risk};
}
if(typeof module!=="undefined") module.exports=continuidad;

// Filtro simétrico de presentación. No cambia las cajas usadas al corregir o medir.
function suavizarVista(f, get, fps, campo=false) {
  const b=get(f);
  if (!b || !b.every(Number.isFinite)) return null;
  const radius=Math.max(1,Math.round(fps*(campo ? .20 : .13)));
  const sum=b.map(v=>v*(radius+1));
  let weight=radius+1;
  for(let j=1;j<=radius;j++){
    const l=get(f-j), r=get(f+j);
    if(!l || !r || !l.every(Number.isFinite) || !r.every(Number.isFinite)) break;
    const valid=q=>campo ? Math.hypot(q[0]-b[0],q[1]-b[1])<.9+12*j/fps :
      Math.abs(q[3]-b[3])<.45*(b[3]-b[1]) &&
      Math.abs(q[0]+q[2]-b[0]-b[2])<(b[3]-b[1])*(.9+14*j/fps);
    if(!valid(l)||!valid(r)) break;
    const w=radius+1-j;
    for(let k=0;k<b.length;k++) sum[k]+=(l[k]+r[k])*w;
    weight+=2*w;
  }
  return sum.map(v=>v/weight);
}
if(typeof module!=="undefined") module.exports.suavizarVista=suavizarVista;
