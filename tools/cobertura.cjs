const fs = require("node:fs"), path = require("node:path"), vm = require("node:vm");
const [src, bank] = process.argv.slice(2);
const ctx = {atob, window:{}, document:{addEventListener(){}}};
for (const script of ["common","cobertura"]) {
  vm.runInNewContext(fs.readFileSync(path.join(__dirname,"../web/assets",script+".js"),"utf8"),ctx);
}
const read = p => JSON.parse(fs.readFileSync(p,"utf8"));
const matches = read(path.join(src,"matches.json"));
const csv = ["partido,segundo,frames,balon_detectado,balon_proyectado,posesion_asignada,max_jugadores_situados,ids_situados,nombres_asociados,dorsales_sin_nombre,pases_propuestos"];
for (const id of Object.keys(read(path.join(bank,"manifest.json")).videos)) {
  const d = ctx.expandTracks(read(path.join(src,id+".json")));
  const names = matches.find(m=>m.id===id).players || {};
  const rows = ctx.coberturaSegundos(d);
  for (const r of rows) {
    const [known,numbers] = ctx.identidadesSegundo(r,d,names);
    csv.push([id,r.sec,r.frames,r.ball,r.projected,r.possession,r.positions,r.ids.size,known,numbers,r.passes].join(","));
  }
  console.log(id,rows.length,rows.filter(r=>!r.ball).length,rows.filter(r=>!r.positions).length);
}
fs.writeFileSync(path.join(bank,"segundos.csv"),csv.join("\n")+"\n");
