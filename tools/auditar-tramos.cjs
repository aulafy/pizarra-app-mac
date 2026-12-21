// Auditoría geométrica. No existe verdad terreno de identidad en estos archivos.
const fs=require("node:fs");
const path=require("node:path");
const propose=require("../web/assets/proponer-tramos.js");
function overlap([,x,y,u,v],[,a,b,c,d]){
  const area=Math.min((u-x)*(v-y),(c-a)*(d-b));
  return area>0 && Math.max(0,Math.min(u,c)-Math.max(x,a))*Math.max(0,Math.min(v,d)-Math.max(y,b))>=.45*area;
}
function audit(file) {
  const {boxes,tracks,meta:{fps}}=JSON.parse(fs.readFileSync(file,"utf8"));
  const summary={match:path.basename(file),anchors:0,segments:0,overlaps:0,gaps:0,nearGaps:0,nearOverlaps:0,examples:[]};
  // Una imagen muestreada por segundo. El dorsal es un marcador de prueba.
  for(let second=0;second*fps<boxes.length;second++){
    let f=Math.floor(second*fps);
    while(f<boxes.length && f<(second+1)*fps && !boxes[f].length) f++;
    if(f>=boxes.length || f>=(second+1)*fps) continue;
    for(const [id,...box] of boxes[f]){
      const player=tracks[id];
      if(player?.role!=="player" || !["A","B"].includes(player.team)) continue;
      summary.anchors++;
      const anchor={track:id,manual:true,display:player.team+"#1",focus:f,box:box.slice(0,4)};
      const proposals=propose(anchor,boxes,tracks,fps,[]);
      summary.segments+=proposals.length;
      for(const dir of [-1,1]){
        const end=proposals.find(r=>Math.sign(r.focus-f)===dir)?.focus;
        let last=f,hit=false,gap=false;
        for(let k=1;k<=Math.round(2*fps);k++){
          const g=f+dir*k;
          if(!boxes[g]) break;
          const current=boxes[g].find(b=>b[0]===id);
          if(!current) continue;
          if(!gap && Math.abs(last-g)>=fps*.5){
            summary.nearGaps++; gap=true;
            if(end!==undefined && dir*(end-g)>=0) summary.gaps++;
          }
          if(!hit && boxes[g].some(b=>b[0]!==id && overlap(current,b))){
            summary.nearOverlaps++; hit=true;
            if(end!==undefined && dir*(end-g)>=0){
              summary.overlaps++;
              if(summary.examples.length<2) summary.examples.push({id,f,g,end});
            }
          }
          last=g;
        }
      }
    }
  }
  return summary;
}
if(process.argv.length<3) throw Error("Indica archivos JSON de partidos");
for(const file of process.argv.slice(2)) console.log(JSON.stringify(audit(file)));
