"use strict";
// Funciones puras. Los intervalos son [inicio, fin) y las pistas solo valen en su vídeo.
const Coach = (() => {
  // Pases y pérdidas del análisis (auto) y los que dejó fuera del recuento por falta de pruebas (check), con su clave.
  function acciones(d) {
    const {fps,frames:n}=d.meta,label=i=>d.tracks[i]?.label,actions=[];
    for (const [source,items] of [["auto",d.eventsAll||d.events],["check",d.summary?.meta?.pending_events??d.meta.pending_events]]) {
      for (const e of items||[]) {
        if(!["pass","turnover"].includes(e.type)||!["A","B"].includes(e.team)||!(e.frame>=0 && e.frame<n)) continue;
        const start=Number.isFinite(e.release_s)&&e.release_s>=0&&Math.round(e.release_s*fps)<=e.frame?Math.round(e.release_s*fps):null;
        const legacy=[e.frame,start,e.from_label??label(e.src),e.to_label??label(e.dst)].join("/");
        actions.push({event:e,frame:e.frame,start,team:e.team,type:e.type,source,reason:e.reason,key:[source,e.team,e.type,legacy].join("|"),legacy});
      }
    }
    return actions;
  }
  // Lo que revisa el entrenador manda en los recuentos de todas las páginas: se quita lo descartado y se suma lo que
  // confirmó de las jugadas fuera del recuento. d.eventsAll guarda lo que dijo el análisis. Devuelve cuántas cambió.
  function aplicarRevision(d,cuaderno,id) {
    d.eventsAll||=d.events;
    const votes=cuaderno?.reviews?.[id]||{},index=new Map(d.tracks.map((t,i)=>[t.label,i]));
    const out=new Set(),add=[];
    for(const a of acciones(d)){
      const review=cuaderno?.books?.[id+"|"+a.team]?.reviews?.[a.key],vote=a.source==="auto"&&a.type==="pass"?votes[a.legacy]:null;
      // si se revisó en las dos pantallas, vale la última: el voto del pase distinto del que guardó el Cuaderno
      const status=vote!=null&&vote!==review?.synced?(vote===2?"no":"yes"):review?.status;
      if(a.source==="auto"&&status==="no")out.add(a.event);
      const src=index.get(a.event.from_label),dst=index.get(a.event.to_label);
      if(a.source==="check"&&status==="yes"&&src!=null&&dst!=null)add.push({...a.event,t:a.event.t??a.frame/d.meta.fps,src,dst});
    }
    d.events=d.eventsAll.filter(e=>!out.has(e)).concat(add).sort((a,b)=>a.frame-b.frame);
    d.revision={quitadas:out.size,sumadas:add.length};
    return out.size+add.length;
  }
  const textoRevision=r=>!r||!(r.quitadas+r.sumadas)?"":`Recuento corregido por el entrenador: acciones descartadas, ${r.quitadas}; añadidas, ${r.sumadas}.`;
  function summarize(d,match) {
    const {fps,frames:n,profile} = d.meta;
    if (!(fps>0 && n>0) || d.possession.length!==n) throw Error("Duración o posesión incompleta");
    const width=Math.max(60,60*Math.ceil(n/fps/60/12));
    const bins=[];
    for (let i=0;Math.round(i*width*fps)<n;i++) {
      const first=Math.round(i*width*fps), end=Math.min(n,Math.round((i+1)*width*fps));
      const b={first,end,seen:0,A:0,B:0,shape:{A:[0,0,0],B:[0,0,0]},phase:{A:[[0,0,0],[0,0,0]],B:[[0,0,0],[0,0,0]]}};
      for (let f=first;f<end;f++) {
        const team=d.tracks[d.possession[f]]?.team;
        if(team==="A"||team==="B") b[team]++;
        if (d.ball?.[f]?.[4]) b.seen++;
        for(const side of ["A","B"]){
          const p=d.shape?.[f]?.[side];
          if (!p || !Number.isFinite(p[0]) || !Number.isFinite(p[1]) || p[0]<=0 || p[1]<=0) continue;
          if(p[0]>(profile?.width||68)||p[1]>(profile?.length||105)) continue;
          if(team==="A"||team==="B"){
            const q=b.phase[side][team===side?0:1];
            q[0]+=p[0];q[1]+=p[1];q[2]++;
          }
          b.shape[side][0]+=p[0]; b.shape[side][1]+=p[1]; b.shape[side][2]++;
        }
      }
      bins.push(b);
    }
    const actions=acciones(d).map(({event,...a})=>a);
    return {fps,n,width,bins,actions,field:[profile?.width||68,profile?.length||105],format:profile?.format||"",strict:!!d.meta.possession_evidence_s,
      unreliable:d.meta.team_relabel?.agree<.5&&!match?.teams_checked};
  }
  // Al volver a analizar, una jugada puede cambiar de fotograma o de etiquetas de jugador y su clave deja de existir.
  // La revisión pasa a la jugada del mismo tipo y equipo más cercana (≤ 0,5 s) que siga sin revisar; si no hay, se conserva.
  function recolocar(data,side,book,votes={}) {
    const mine=data.actions.filter(e=>e.team===side),keys=new Set(mine.map(e=>e.key)),max=.5*data.fps;
    let moved=0;
    for(const [key,value] of Object.entries(book.reviews||{})){
      if(keys.has(key))continue;
      const [,team,type,legacy=""]=key.split("|"),frame=parseInt(legacy);
      if(team!==side||!Number.isFinite(frame))continue;
      const near=mine.filter(e=>e.type===type&&!book.reviews[e.key]&&Math.abs(e.frame-frame)<=max)
        .sort((a,b)=>Math.abs(a.frame-frame)-Math.abs(b.frame-frame))[0];
      if(!near)continue;
      book.reviews[near.key]=value;delete book.reviews[key];moved++;
    }
    return moved+votosRecolocados(votes,data.actions.filter(e=>e.type==="pass"&&e.source==="auto").map(e=>({key:e.legacy,frame:e.frame})),max);
  }
  // Igual para los votos de la revisión de pases {clave: voto}. Los antiguos se dejan: no estorban.
  function votosRecolocados(votes,passes,max) {
    const keys=new Set(passes.map(p=>p.key));
    let moved=0;
    for(const [key,value] of Object.entries(votes)){
      const frame=parseInt(key);
      if(!value||keys.has(key)||!Number.isFinite(frame))continue;
      const near=passes.filter(p=>votes[p.key]==null&&Math.abs(p.frame-frame)<=max)
        .sort((a,b)=>Math.abs(a.frame-frame)-Math.abs(b.frame-frame))[0];
      if(near){votes[near.key]=value;moved++;}
    }
    return moved;
  }
  function events(data,side,book={},votes={}) {
    const auto=data.actions.filter(e=>e.team===side).map(e=>{
      const legacy=e.type==="pass"&&e.source==="auto"?votes[e.legacy]:0;
      const status=legacy===1?"yes":legacy===2?"no":"open";
      const review=book.reviews?.[e.key];
      // La revisión de pases puede cambiar también desde la pantalla de partido.
      return {...e,status,...review,...(e.type==="pass" && e.source==="auto" && review?.synced!=null && votes[e.legacy]!=null && votes[e.legacy]!==review.synced ? {status} : {})};
    });
    return auto.concat(book.manual||[]).filter(e=>e.frame>=0 && e.frame<data.n).sort((a,b)=>a.frame-b.frame);
  }
  function measure(data,side,actions,bin=-1,player="") {
    const list=bin<0?data.bins:[data.bins[bin]];
    const first=list[0].first,end=list[list.length-1].end;
    const sum=fn=>list.reduce((v,b)=>v+fn(b),0);
    const assigned=sum(b=>b.A+b.B),samples=sum(b=>b.shape[side][2]);
    const phase=[0,1].map(i=>{
      const n=sum(b=>b.phase[side][i][2]);
      return {seconds:n/data.fps, values:[0,1].map(j=>n>=10*data.fps&&!data.unreliable?sum(b=>b.phase[side][i][j])/n:null)};
    });
    const rows=actions.filter(e=>e.frame>=first && e.frame<end && (!player||e.player===player));
    const accepted=rows.filter(e=>e.status==="yes");
    const count=type=>accepted.filter(e=>e.type===type).length;
    return {first,end,phase,duration:(end-first)/data.fps,assigned:assigned/data.fps,coverage:assigned/(end-first),
      share:assigned>=.1*(end-first)?sum(b=>b[side])/(assigned||1):null,ball:sum(b=>b.seen)/(end-first),
      breadth:samples?sum(b=>b.shape[side][0])/samples:null,depth:samples?sum(b=>b.shape[side][1])/samples:null,
      shapeSeconds:samples/data.fps,rows,accepted:accepted.length,passes:count("pass"),losses:count("turnover"),
      recoveries:count("recovery"),shots:count("shot"),open:rows.filter(e=>e.status==="open").length};
  }
  function comparable(a,b){
    return !!(a.group && a.group===b.group && a.format && a.format===b.format &&
      a.id!==b.id && a.strict===b.strict && a.date && b.date && b.date<a.date);
  }
  // Agregación ponderada por tiempo con dueño, no por número de archivos.
  function reference(rows){
    const usable=rows.filter(r=>r.coverage>=.5 && r.share!=null && !r.unreliable);
    const weight=usable.reduce((s,r)=>s+r.assigned,0);
    return weight?usable.reduce((s,r)=>s+r.share*r.assigned,0)/weight:null;
  }
  // Excel abre bien el archivo con un doble clic: «;» y coma decimal en español, «,» y punto en inglés.
  function csv(rows,en=globalThis.PIZARRA_LANG==="en"){
    const quote=value=>{
      if(typeof value==="number")
        return !Number.isFinite(value)?"":en?String(+value.toFixed(3)):String(+value.toFixed(3)).replace(".",",");
      const s=String(value??"");
      return '"'+(/^\s*[=+@-]/.test(s)?"'":"")+s.replaceAll('"','""')+'"';
    };
    return "\ufeff"+rows.map(row=>row.map(quote).join(en?",":";")).join("\r\n");
  }
  // Las revisiones usan extremos inclusivos. Cada paso necesita sus dos extremos
  // dentro del mismo tramo aceptado. Nunca se suma el salto entre dos pistas.
  function reviewedStats(data,rows,display) {
    const {fps,frames}=data.meta;
    const spans=rows.filter(r=>r.display===display && r.decision===1 && r.track!=null && r.end>r.start)
      .sort((a,b)=>a.start-b.start);
    if (!spans.length || !(fps>0)) return null;
    let last=-1, duration=0, measured=0, distance=0, passes=0, received=0;
    const coverage={missing:0,estimated:0,speed:0};
    const events=data.events||[];
    const timed=events.some(e=>e.type==="pass" && Number.isFinite(e.release_s) && e.release_s>=0);
    for(const r of spans){
      const t=data.tracks[r.track];
      if (!t || !Number.isInteger(r.start) || !Number.isInteger(r.end) ||
          r.start<=last || r.end>=frames) return null;
      last=r.end;
      duration+=r.end-r.start;
      const valid=f=>{
        const i=f-t.f0;
        return Number.isFinite(t.x[i]) && Number.isFinite(t.y[i]) &&
          !t.est?.some(([a,b])=>a<=i && i<=b);
      };
      // Clasificar el intervalo completo, incluida la vuelta desde un hueco.
      const reason=f=>{
        const i=f-t.f0;
        if(!Number.isFinite(t.x[i]) || !Number.isFinite(t.y[i])) return "missing";
        if(!valid(f)) return "estimated";
        return Number.isFinite(t.v[i]) && t.v[i]>=0 ? null : "speed";
      };
      let previous=reason(r.start);
      for(let f=r.start+1;f<=r.end;f++){
        const i=f-t.f0, current=reason(f);
        const cause=["missing","estimated","speed"].find(key=>key===previous || key===current);
        if(cause) coverage[cause]++;
        else {
          measured++;
          distance+=Math.hypot(t.x[i]-t.x[i-1],t.y[i]-t.y[i-1]);
        }
        previous=current;
      }
      for(const e of events){
        if(e.type!=="pass" || e.team!==t.team || !Number.isInteger(e.frame) || e.frame>=frames) continue;
        if(e.dst===r.track && e.frame>=r.start && e.frame<=r.end && valid(e.frame)) received++;
        if(e.src!==r.track || !Number.isFinite(e.release_s) || e.release_s<0) continue;
        const f=Math.round(e.release_s*fps);
        if(f>=r.start && f<=r.end && f<=e.frame && valid(f)) passes++;
      }
    }
    return {duration:duration/fps,measured:measured/fps,distance:measured?distance:null,
      passes:timed?passes:null,received,spans:spans.length,coverage:Object.fromEntries(Object.entries(coverage).map(([k,v])=>[k,v/fps]))};
  }
  return {reviewedStats,summarize,aplicarRevision,textoRevision,recolocar,votosRecolocados,events,measure,comparable,reference,csv};
})();
if(typeof module!=="undefined") module.exports=Coach;
