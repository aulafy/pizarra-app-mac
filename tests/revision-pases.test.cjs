const {test} = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const context = {};
vm.runInNewContext(fs.readFileSync(require.resolve("../web/assets/revision-pases.js"), "utf8"), context);

test("Cuenta detecciones simultáneas y conserva salidas desconocidas", () => {
  const data = {
    meta:{fps:10}, tracks:[{label:"A1"},{label:"A2"}],
    boxes:[[[0]], [[0]], [], [[1]], [[1]]],
    ball:[true,false,true,false,true].map(d => [0,0,0,0,d]),
    events:[{type:"pass",src:0,dst:1,frame:4,release_s:0},
            {type:"pass",src:0,dst:1,frame:4}, {type:"turnover"}]
  };
  const results = context.passSamples(data);
  assert.equal(results.length,2);
  assert.equal(results[0].a,1);
  assert.equal(results[0].b,1);
  assert.equal(results[1].a,null);
  assert.notEqual(results[0].key,results[1].key);
});

vm.runInNewContext(fs.readFileSync(require.resolve("../web/assets/cobertura.js"), "utf8"), context);
test("Separa dorsales, nombres y ubicaciones interpoladas por segundo", () => {
  const d = {meta:{fps:2.5,frames:5},boxes:Array.from({length:5},()=>[[0]]),
    tracks:[{label:"A1",role:"player",team:"A",f0:0,x:[0,1,2,3,4],y:[1,1,1,1,1],
      est:[[2,2]],pseg:[[0,1,"#7",0],[2,4,"Ana",1]]}],
    ball:[[0,0,1,1,false],[0,0,null,null,true],null,[0,0,0,0,true],null],
    possession:[0,-1,-1,-1,-1],events:[{frame:3,type:"pass"}]};
  const [a,b]=context.coberturaSegundos(d);
  assert.deepEqual([a.frames,a.ball,a.projected,a.possession,b.frames,b.passes,b.projected],[3,1,0,1,2,1,1]);
  assert.deepEqual([...context.identidadesSegundo(a,d,{})],[0,1]);
  assert.deepEqual([...context.identidadesSegundo(b,d,{})],[1,0]);
  assert.deepEqual([...context.identidadesSegundo(a,d,{A1:"Ana"})],[1,0]);
});

test("Agrupa segundos sin balón y respeta el último segundo parcial", () => {
  const rows = [0,0,1,0,1,0].map((ball,sec)=>({ball,sec,frames:sec===5?3:25}));
  const runs = context.tramosSinBalon(rows);
  assert.deepEqual(Array.from(runs,r=>[r.start,r.end,r.frames]),[[0,1,50],[3,3,25],[5,5,3]]);
  assert.equal(context.tramosSinBalon([{ball:1}]).length,0);
});
test("Un dorsal local no atribuye la pista completa cuando hay huecos o cambios",()=>{
  const t={label:"A17",pname:"#10",pname_src:"dorsal",f0:8,n:6,pseg:[[0,2,"#10",1],[3,5,"#4",1]]};
  assert.equal(context.nombreGlobal(t),null);
  assert.equal(context.pistaEnRevision(t,{}),true);
  assert.equal(context.pistaEnRevision(t,{A17:"Pablo"}),false);
  assert.equal(context.identidadTemporal(t,12)[0],"#4");
  for (const pseg of [[],[[0,2,"#10",1]],[[0,5,"#10",0]],[[0,1,"#10",1],[3,5,"#10",1]]])
    assert.equal(context.nombreGlobal({...t,pseg}),null);
  assert.equal(context.nombreGlobal({...t,pseg:[[0,2,"#10",1],[3,5,"#10",0]]}),"#10");
});
