const test=require("node:test");
const assert=require("node:assert/strict");
const propose=require("../web/assets/proponer-tramos.js");
const anchor={track:null,manual:true,display:"A#6",focus:25,box:[0,0,20,50]};
const players=[{team:"A",role:"player",label:"A1"},{team:"B",role:"player",label:"B1"}];
function run(edit=()=>{},rows=[]) {
  const boxes=Array.from({length:51},(_,f)=>f===25?[]:[[0,...anchor.box]]);
  edit(boxes);
  return propose(anchor,boxes,players,10,rows);
}
test("Una marca aislada genera dos propuestas pendientes limitadas a dos segundos",()=>{
  assert.deepEqual(run().map(r=>[r.start,r.end,r.decision]),[[5,24,0],[26,45,0]]);
});
test("Se detiene al cruzarse un rival o cambiar la pista",()=>{
  assert.deepEqual(run(b=>{b[20].push([1,...anchor.box]); b[30][0][0]=1;}).map(r=>r.focus),[21,29]);
});
test("Respeta correcciones previas y no salta huecos largos",()=>{
  assert.deepEqual(run(b=>{b[26]=[]; b[27]=[];},[{start:23,end:23,track:0,display:"A#7"}]),[]);
});
test("Un dibujo sobre una detección impide cambiar de pista al primer paso",()=>{
  assert.deepEqual(run(b=>{b[25]=[[2,...anchor.box]];}),[]);
});
test("Un torso superpuesto corta la propuesta aunque los pies estén lejos",()=>{
  assert.deepEqual(run(b=>{b[20].push([-26,0,20,20,100]);}).map(r=>r.focus),[21,45]);
});
test("Explica al entrenador el solapamiento en el origen",()=>{
  const boxes=Array.from({length:51},()=>[[0,...anchor.box]]);
  boxes[25].push([1,0,25,20,100]);
  const info={};
  assert.deepEqual(propose(anchor,boxes,players,10,[],info),[]);
  assert.equal(info.occlusion,true);
});
const {proponerReaparicion}=propose;
test("Una nueva pista tras el hueco queda pendiente solo en la imagen observada",()=>{
  const boxes=Array.from({length:51},()=>[]);
  for(const f of [22,25]) boxes[f]=[[0,...anchor.box]];
  for(const f of [35,38]) boxes[f]=[[2,...anchor.box]];
  const tracks=[...players,{...players[0],label:"A3"}];
  const r=proponerReaparicion({...anchor,track:0},boxes,tracks,10,1);
  assert.deepEqual([r.start,r.end,r.track,r.decision],[35,35,2,0]);
  assert.equal(proponerReaparicion(anchor,boxes,tracks,10,4),null);
  boxes[35].push([1,...anchor.box]);
  assert.equal(proponerReaparicion(anchor,boxes,tracks,10,1),null);
});
test("Equipación compara ambas bandas, ignora el fondo y exige muestras completas",()=>{
  const {coincideEquipacion}=propose;
  const rgb=Array(288).fill(100);
  const other=rgb.slice();
  other.fill(255,0,48);
  assert.ok(coincideEquipacion(rgb,other));
  other.fill(20,120,168);
  assert.ok(!coincideEquipacion(rgb,other));
  assert.ok(!coincideEquipacion(rgb,null));
});
test("Los recortes de contexto terminan antes de un cruce y respetan las marcas",()=>{
  const row={...anchor,track:0,manual:false,sourceFocus:15};
  const boxes=Array.from({length:51},()=>[[0,...anchor.box]]);
  boxes[34].push([1,...anchor.box]);
  const frames=propose.muestrasCercanas(row,boxes,players,10,[{start:15,end:15,track:0,display:"A#6"}]);
  assert.equal(frames.length,4);
  assert.equal(frames[0].focus,16);
  assert.equal(frames.at(-1).focus,33);
  assert.ok(frames.every(r=>r.focus!==25 && r.track===0));
  boxes[25].push([1,...anchor.box]);
  assert.deepEqual(propose.muestrasCercanas(row,boxes,players,10,[]),[]);
});
test("El detalle de camiseta requiere contraste central y funciona con ambas polaridades",()=>{
  const {detalleCamiseta}=propose;
  for(const background of [0,255]){
    const pixels=new Uint8ClampedArray(24*24*4).fill(background);
    assert.equal(detalleCamiseta(pixels),0);
    for(let y=6;y<18;y++) for(let x=10;x<14;x++){
      const index=(y*24+x)*4;
      pixels.fill(255-background,index,index+3);
    }
    assert.ok(detalleCamiseta(pixels)>18);
  }
  assert.equal(detalleCamiseta([]),0);
});
