// SoccerTrack v2 MOT. Solo las cajas se entregan al algoritmo, sin IDs ni imágenes intermedias.
const fs=require('node:fs');
const {buscarReaparicion,coincideEquipacion}=require('../web/assets/proponer-tramos.js');
function evaluate(file) {
  const path=require("node:path");
  const samples=process.env.EQUIPACION && JSON.parse(fs.readFileSync(path.join(process.env.EQUIPACION,path.basename(file,".txt")+".json")));
  const key=([x,y,u,v])=>[Math.round(x),Math.round(y),Math.round(x)+Math.round(u-x),Math.round(y)+Math.round(v-y)].join(",");
  const frames=[];
  for(const line of fs.readFileSync(file,'utf8').trim().split(/\r?\n/)){
    const [f,id,x,y,w,h]=line.split(',').map(Number);
    (frames[f]??=[]).push([id,x,y,x+w,y+h]);
  }
  if(!frames.length || Array.from(frames).some(a=>a?.length!==22 || new Set(a.map(b=>b[0])).size!==22))
    throw Error('Se requieren 22 identidades por imagen');
  const hide=a=>a.map(b=>[null,...b.slice(1)]);
  for(const seconds of [1,2,4]){
    if(samples && seconds>2) continue;
    let total=0,correct=0,wrong=0,absentWrong=0;
    for(let f=8;f+seconds*25+8<frames.length;f+=125){
      const before=frames[f],after=frames[f+seconds*25];
      const a=hide(before),b=hide(after);
      const context=[hide(frames[f-8]),hide(frames[f+seconds*25+8]),8/25];
      for(const [id,...box] of before){
        const index=after.findIndex(r=>r[0]===id);
        if(index<0) throw Error('Identidad ausente');
        function search(candidates,next){
          const args=[box,a,candidates,seconds,context[0],next,context[2]];
          const base=buscarReaparicion(...args);
          if(base || !samples) return base;
          const extra=buscarReaparicion(...args,true);
          if(process.env.SIN_COLOR==="1") return extra;
          return extra && coincideEquipacion(samples[f][key(box)],samples[f+seconds*25][key(extra.slice(1))]) ? extra : null;
        }
        const found=search(b,context[1]);
        if(found===b[index]) correct++;
        else if(found) wrong++;
        if(search(b.filter((_,i)=>i!==index),hide(frames[f+seconds*25+8].filter(r=>r[0]!==id)))) absentWrong++;
        total++;
      }
    }
    console.log(JSON.stringify({clip:require('node:path').basename(file),seconds,total,correct,wrong,absentWrong}));
  }
}
for(const file of process.argv.slice(2)) evaluate(file);
