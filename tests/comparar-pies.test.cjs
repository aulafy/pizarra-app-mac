const {test} = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const ctx = {window:{},document:{addEventListener(){}}};
vm.runInNewContext(fs.readFileSync(require.resolve("../web/assets/common.js"),"utf8"),ctx);
const meta = {pitch_m:[105,68],width:1920,height:1080};
const tracks = ["player","referee","goalkeeper","player"].map(role=>({role}));
const current = [.05,0,0,0,.05,0,0,0,1];
const robust = [.05,0,3,0,.05,4,0,0,1];
const box = [0,20,10,60,100];
function run(boxes, candidate=robust) {
  return ctx.comparePlayerFeet(boxes,tracks,{current,robust:candidate},meta);
}
test("Mismo pie y distancia conocida",()=>{
  const r=run([box,[1,...box.slice(1)],[2,...box.slice(1)]]);
  assert.equal(r.pairs.length,2);
  assert.deepEqual([...r.pairs[0].current],[2,5]);
  assert.equal(r.pairs[0].delta,5);
});
test("Excluye cajas repetidas, incompletas, sin pista y recortadas",()=>{
  const r=run([box,box,[-1,10,10,50,100],[2,0,0,20,1080],[3,0,0,10,NaN]]);
  assert.equal(r.pairs.length,0);
  assert.equal(r.missing,5);
});
test("No recorta proyecciones fuera del campo ni acepta el horizonte",()=>{
  for (const H of [[1,0,200,0,1,0,0,0,1],[1,0,0,0,1,0,0,1,-100]]) {
    assert.equal(run([box],H).outside,1);
  }
});
test("Ordena por diferencia sin modificar los datos",()=>{
  const boxes=[box,[3,80,0,120,100]];
  const orig=JSON.stringify(boxes);
  const r=run(boxes,[.1,0,0,0,.05,0,0,0,1]);
  assert.equal(r.pairs[0].id,3);
  assert.equal(JSON.stringify(boxes),orig);
});
