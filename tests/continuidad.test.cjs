const {test}=require("node:test");
const assert=require("node:assert/strict");
const run=require("../web/assets/continuidad.js");
const tracks=["A","A","A","B"].map(team=>({team,role:"player"}));
const b=(i,x)=>[i,x,0,x+20,100];
test("Mantiene al jugador aunque el resto siga visible, sin alterar los datos",()=>{
  const rows=[[b(0,0)],[b(1,100)],[],[],[b(0,20)]];
  const {extra}=run(rows,tracks,30);
  assert.deepEqual(extra.get(2),[b(0,10)]);
  assert.deepEqual(rows[2],[]);
});
test("Cruce ambiguo y ausencia larga",()=>{
  const rows=[[b(0,0),b(1,15)],...Array(15).fill([]),[b(0,30)]];
  const {extra,risk}=run(rows,tracks,30);
  assert.equal(extra.size,0);
  assert.deepEqual([...risk.get(0)].sort(),[0,1]);
  assert.ok(risk.get(16).has(0));
});
test("Reaparición breve con velocidad compatible, sin rival ni alternativa",()=>{
  function resume(...ids){
    return run([[b(0,0)],[b(0,5)],[],[],...([20,25].map(x=>ids.map(i=>b(i,x))))],tracks,30).alias;
  }
  assert.equal(resume(1).get(1),0);
  assert.equal(resume(1,2).size,0);
  assert.equal(resume(3).size,0);
});
test("Nunca interpolar sobre un compañero en un hueco largo ni unir IDs simultáneos",()=>{
  const rows=[[b(0,0)],[b(0,5)],[b(1,10)],[b(1,15)],[],[b(0,25),b(1,25)]];
  const {extra,alias}=run(rows,tracks,30);
  assert.equal(alias.size,0);
  assert.equal(extra.get(2),undefined);
});
const smooth=run.suavizarVista;
test("Suaviza oscilaciones sin retrasar un paneo ni cambiar los datos",()=>{
  const path=Array.from({length:15},(_,i)=>[i*4,20,i*4+32,100]);
  assert.deepEqual(smooth(7,f=>path[f],30),path[7]);
  path[7][3]+=10;
  assert.ok(smooth(7,f=>path[f],30)[3]<104);
  assert.equal(path[7][3],110);
});
test("No cruza huecos, cambios de plano ni posiciones ausentes",()=>{
  const path=[[1,1],[1,1],[80,40],null,[2,1]];
  assert.deepEqual(smooth(1,f=>path[f],30,true),[1,1]);
  assert.equal(smooth(3,f=>path[f],30,true),null);
  assert.deepEqual(smooth(4,f=>path[f],30,true),[2,1]);
});
