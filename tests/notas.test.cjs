const {test} = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs"), vm = require("node:vm");
const codigo = fs.readFileSync(require.resolve("../web/assets/notas.js"), "utf8") + "\n;globalThis.N=Notas";

// navegador y servidor de mentira: el servidor une como analytics/biblioteca.py
function entorno(local = {}, server = {books:{},players:[],reviews:{}}) {
  const box = new Map(Object.entries(local).map(([k,v]) => [k, JSON.stringify(v)]));
  const e = {server, caido:false, puts:0, box};
  const ctx = vm.createContext({console, setTimeout:(f)=>{e.timer=f;return 1}, clearTimeout(){e.timer=null},
    localStorage:{getItem:k=>box.get(k)??null,setItem:(k,v)=>box.set(k,v),removeItem:k=>box.delete(k)},
    fetch:async(u,o)=>{
      if(e.caido)throw Error("caído");
      if(o?.method!=="PUT")return {ok:true,json:async()=>JSON.parse(JSON.stringify(server))};
      const c=JSON.parse(o.body);e.puts++;
      Object.assign(server.books,c.books);
      server.players=[...new Map([...server.players,...c.players].map(p=>[p.id,p])).values()];
      for(const [m,v] of Object.entries(c.reviews))server.reviews[m]={...server.reviews[m],...v};
      return {ok:true};
    }});
  vm.runInContext(codigo, ctx);
  e.N = ctx.N;
  e.pasa = async () => { const f=e.timer; e.timer=null; if(f)await f(); await new Promise(r=>setImmediate(r)); };
  return e;
}
const json = x => JSON.parse(JSON.stringify(x));

test("Sube una vez lo que solo estaba en el navegador y respeta lo del servidor", async () => {
  const e = entorno({"pizarra.cuaderno.v1":{books:{"p1|A":{group:"viejo"},"p2|A":{group:"solo aquí"},"otro|A":{}},players:[{id:"j",name:"Ana"}]},
    "pizarra.review.v1.p2":{k:2}}, {books:{"p1|A":{group:"servidor"}},players:[],reviews:{}});
  const db = json(await e.N.cargar([{id:"p1"},{id:"p2"}]));
  assert.equal(db.books["p1|A"].group,"servidor"); assert.equal(db.books["p2|A"].group,"solo aquí"); assert.equal(db.reviews.p2.k,2);
  await e.pasa();
  assert.deepEqual(Object.keys(e.server.books).sort(),["p1|A","p2|A"]); assert.equal(e.server.players.length,1);
  await e.N.cargar([{id:"p1"},{id:"p2"}]); await e.pasa();
  assert.equal(e.puts,1);
});

test("Con el servidor parado no se pierde nada, ni cerrando la página", async () => {
  const e = entorno(); let estado; e.N.escucha(x=>estado=x);
  e.caido = true;
  e.N.guardar({books:{"p1|A":{v:1}}}); await e.pasa();
  assert.equal(estado,"sin-servidor");
  e.N.guardar({books:{"p1|A":{v:2}},reviews:{p1:{k:1}}}); await e.pasa();
  const otra = entorno(Object.fromEntries([...e.box].map(([k,v])=>[k,JSON.parse(v)])), e.server);   // se reabre
  assert.equal((await otra.N.cargar([{id:"p1"}])).books["p1|A"].v,2);
  await otra.pasa(); await new Promise(r=>setImmediate(r));
  assert.deepEqual(e.server,{books:{"p1|A":{v:2}},players:[],reviews:{p1:{k:1}}});
  assert.equal(otra.box.has("pizarra.notas.pendientes"),false);
});

test("Al borrar un partido no queda rastro en el navegador", () => {
  const e = entorno({"pizarra.cuaderno.v1":{books:{"p1|A":{},"p2|A":{}},players:[]},"pizarra.review.v1.p1":{k:1}});
  e.N.olvidar("p1");
  assert.deepEqual(Object.keys(JSON.parse(e.box.get("pizarra.cuaderno.v1")).books),["p2|A"]);
  assert.equal(e.box.has("pizarra.review.v1.p1"),false);
});

test("Al olvidar el partido se borran solo sus decisiones de identidad", () => {
  const e = entorno({"pizarra.identity.p1":[1], "pizarra.identity.p2":[2]});
  e.N.olvidar("p1");
  assert.equal(e.box.has("pizarra.identity.p1"), false);
  assert.equal(e.box.get("pizarra.identity.p2"), "[2]");
});
