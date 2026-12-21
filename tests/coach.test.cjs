const {test}=require("node:test");
const assert=require("node:assert/strict");
const {summarize,events,measure,reference,comparable}=require("../web/assets/coach.js");

function sample(){
  return {
    meta:{frames:121,fps:2,profile:{format:"f11"},possession_evidence_s:.75},
    tracks:[{label:"A1",team:"A"},{label:"B2",team:"B"},{label:"A3",team:"A"}],
    shape:Array.from({length:121},(_,i)=>({A:i<40?[20,30]:[42,47]})),
    possession:Array.from({length:121},(_,i)=>i<40?0:i<80?1:-1),
    ball:[[0,1,1,2,true],[1,1,2,3,false]],
    events:[{frame:2,release_s:.5,src:0,dst:2,team:"A",type:"pass"},{frame:120,team:"B",type:"turnover"}],
    summary:{meta:{pending_events:[{team:"A",type:"turnover",reason:"salto",frame:34}]}}
  };
}
test("Una ventana parcial conserva el último fotograma y no lo cuenta dos veces",()=>{
  const d=summarize(sample());
  assert.deepEqual(d.bins.map(b=>[b.first,b.end]),[[0,120],[120,121]]);
  const a=events(d,"B");
  assert.equal(measure(d,"B",a,0).rows.length,0);
  assert.equal(measure(d,"B",a,1).rows.length,1);
  assert.equal(measure(d,"B",a,1).share,null);
});
test("Cobertura sobre vídeo y posesión sobre segundos asignados tienen denominadores distintos",()=>{
  const d=summarize(sample()),m=measure(d,"A",[]);
  assert.equal(m.share,.5);
  assert.equal(m.assigned,40);
  assert.equal(m.coverage,80/121);
  assert.equal(m.ball,1/121);
  assert.deepEqual(m.phase.map(p=>p.values),[[20,30],[42,47]]);
  d.unreliable=true;
  assert.equal(measure(d,"A",[]).phase[0].values[0],null);
});
test("No se confirma una propuesta automáticamente y se respetan los votos de partido",()=>{
  const d=summarize(sample());
  assert.equal(measure(d,"A",events(d,"A")).accepted,0);
  const a=events(d,"A",{},{"2/1/A1/A3":1});
  assert.equal(measure(d,"A",a).passes,1);
  assert.equal(measure(d,"A",a).losses,0);
  assert.equal(measure(d,"A",a).open,1);
});
test("La ficha individual solo incluye atribuciones del técnico",()=>{
  const d=summarize(sample());
  const a=events(d,"A",{manual:[{frame:12,player:"id1",type:"recovery",status:"yes"},{frame:19,player:"id2",type:"shot",status:"yes"}]});
  const m=measure(d,"A",a,-1,"id1");
  assert.equal(m.recoveries,1);
  assert.equal(m.shots,0);
  assert.equal(m.rows.length,1);
});
test("Comparación explícita de la misma plantilla y modalidad sin confundir rivales, duplicados ni métodos",()=>{
  const a={id:"a",side:"A",group:"Juvenil",date:"2026-03-10",format:"f11",strict:true};
  const b={...a,id:"b",side:"B",date:"2026-03-02"};
  assert.ok(comparable(a,b));
  for (const change of [{group:""},{group:"Otro"},{date:a.date},{date:""},{strict:false},{format:"f8"},{id:"a"}])
    assert.ok(!comparable(a,{...b,...change}));
});
test("Histórico ponderado por segundos de posesión asignada con filtro de calidad",()=>{
  const x={coverage:.7,share:.4,assigned:300};
  assert.equal(reference([x,{...x,share:.8,assigned:100},{...x,share:1,coverage:.2}]),.5);
  assert.equal(reference([{...x,unreliable:true}]),null);
});
test("No confundir votos de un pase con una pérdida pendiente y actualizar votos posteriores",()=>{
  const d=summarize(sample()), e=d.actions[0];
  const book={reviews:{[e.key]:{status:"open",synced:0,player:"8"}}};
  const item=events(d,"A",book,{[e.legacy]:1})[0];
  assert.equal(item.status,"yes");
  assert.equal(item.player,"8");
});
test("CSV conserva comentarios y neutraliza fórmulas",()=>{
  const {csv}=require("../web/assets/coach.js");
  assert.equal(csv([['=x','"texto"; prueba']]),'\ufeff"\'=x";"""texto""; prueba"');
  assert.equal(csv([["a",12.5,-3,null,NaN]]),"\ufeff\"a\";12,5;-3;\"\";");
  assert.equal(csv([["a",12.5]],true),"\ufeff\"a\",12.5");
});

test("La revisión del entrenador cambia el recuento y sigue a la jugada tras volver a analizar", () => {
  const Coach=require("../web/assets/coach.js");
  const datos=(f)=>({meta:{fps:10,frames:100,pending_events:[{type:"pass",team:"A",frame:80,from_label:"A1",to_label:"A2",release_s:7}]},
    tracks:[{label:"A1",team:"A"},{label:"A2",team:"A"}],possession:Array(100).fill(0),
    events:[{type:"pass",team:"A",src:0,dst:1,frame:f},{type:"pass",team:"A",src:1,dst:0,frame:50},{type:"turnover",team:"A",src:1,dst:0,frame:60}]});
  let d=datos(20);
  const k=Coach.summarize(d).actions.map(a=>a.key),legacy=Coach.summarize(d).actions[0].legacy;
  const c={books:{"p|A":{reviews:{[k[2]]:{status:"no"},[k[3]]:{status:"yes"}}}},reviews:{p:{[legacy]:2}}};
  assert.equal(Coach.aplicarRevision(d,c,"p"),3);
  assert.deepEqual(d.events.map(e=>e.frame),[50,80]);
  assert.deepEqual([d.events[1].src,d.events[1].dst,d.events[1].t],[0,1,8]);
  assert.match(Coach.textoRevision(d.revision),/descartadas, 2; añadidas, 1/);
  Coach.aplicarRevision(d,{reviews:{p:{}}},"p");assert.equal(d.events.length,3);           // deshacer vuelve a lo original
  // otro análisis: el pase está 3 fotogramas después, y otro a 2 s no se confunde con él
  d=datos(23);
  const resumen=Coach.summarize(d),votos=c.reviews.p,book={reviews:{[k[0]]:{status:"yes"}},manual:[]};
  assert.equal(Coach.recolocar(resumen,"A",book,votos),2);
  assert.equal(votos[resumen.actions[0].legacy],2);assert.equal(book.reviews[resumen.actions[0].key].status,"yes");
  assert.equal(Coach.recolocar(Coach.summarize(datos(45)),"A",{reviews:{},manual:[]},{[legacy]:2}),0);
});
test("La ficha separa tramos, omite huecos, fotos y rechazos, y usa el instante del pase",()=>{
  const {reviewedStats}=require("../web/assets/coach.js");
  const t={team:"A",f0:0,x:[0,1,2,3,4,50,51,52],y:Array(8).fill(0),v:Array(8).fill(5),est:[[2,2]]};
  const data={meta:{fps:2,frames:8},tracks:[t],events:[
    {type:"pass",team:"A",src:0,frame:5,release_s:1.5},
    {type:"pass",team:"A",src:0,frame:6,release_s:1},
    {type:"pass",team:"A",dst:0,frame:7},
    {type:"pass",team:"A",src:0,frame:6},
    {type:"pass",team:"A",src:0,frame:6,release_s:2.5}]};
  const row={track:0,decision:1,display:"A#6",start:0,end:4};
  const rows=[row,{...row,start:6,end:7},{...row,start:5,end:5},{...row,decision:2},
    {...row,decision:0},{...row,display:"A#4"}];
  assert.deepEqual(reviewedStats(data,rows,"A#6"),{duration:2.5,measured:1.5,distance:3,passes:1,received:1,spans:2,coverage:{missing:0,estimated:1,speed:0}});
  assert.equal(reviewedStats(data,[row,row],"A#6"),null);
  assert.equal(reviewedStats(data,[rows[2]],"A#6"),null);
  t.v.fill(null);
  data.events=[];
  const stats=reviewedStats(data,rows,"A#6");
  assert.equal(stats.distance,null);
  assert.equal(stats.passes,null);
});

test("Cada intervalo tiene una sola causa, incluso al recuperar la posición",()=>{
  const t={f0:0,x:[null,1,2,3,4,5],y:[0,0,0,0,0,0],v:[null,1,null,1,1,1],est:[[3,3]]};
  const data={meta:{fps:2,frames:6},tracks:[t]};
  const row={track:0,decision:1,display:"A#6",start:0,end:5};
  const s=require("../web/assets/coach.js").reviewedStats(data,[row],"A#6");
  assert.deepEqual(s.coverage,{missing:.5,estimated:1,speed:.5});
  assert.equal(s.duration,s.measured+Object.values(s.coverage).reduce((a,b)=>a+b,0));
});
