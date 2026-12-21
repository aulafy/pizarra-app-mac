const {test} = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const ctx = {window:{},document:{addEventListener(){}}};
vm.runInNewContext(fs.readFileSync(require.resolve("../web/assets/common.js"),"utf8"),ctx);
test("Validación con marcas externas al ajuste",()=>{
  const pairs = [[0,0],[90,0],[90,54],[0,54],[25,16],[68,39]].map(([x,y])=>[[x*5+10,y*6+30],[x,y]]);
  assert.equal(ctx.independentErrors(pairs.slice(0,4)).length,0);
  assert.equal(ctx.independentErrors(pairs).length,6);
  assert.ok(Math.max(...ctx.independentErrors(pairs)) < .00001);
  pairs[4][1][0]+=3;
  assert.ok(Math.max(...ctx.independentErrors(pairs))>2.9);
});
test("Una línea solo aporta la dimensión conocida",()=>{
  const pairs = [[0,0],[100,0],[100,60],[0,60],[25,16],[68,39]].map(p=>[p,p.slice()]);
  pairs[5][1][1]=NaN;
  assert.equal(ctx.independentErrors(pairs).length,6);
  assert.ok(Math.max(...ctx.independentErrors(pairs))<.00001);
});
