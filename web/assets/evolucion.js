"use strict";
(async function(){
  const local=window.COACH_DEMO, media=$("film");
  const labels={pass:"Pase completado",turnover:"Pérdida",recovery:"Recuperación",shot:"Tiro",support:"Apoyo",press:"Presión",other:"Otra acción"};
  const reasons={salto:"Salto del balón",sin_balon:"Balón sin localizar",disputa:"Disputa"};
  const status={open:"Pendiente",yes:"Confirmada",no:"Descartada"};
  const tr=s=>window.t?window.t(s):s;
  const option=(value,label)=>`<option value="${esc(value)}">${esc(label)}</option>`;
  const pct=x=>x==null?"—":fmt(100*x)+" %";
  let db={books:{},players:[],reviews:{}};                  // lo carga Notas (assets/notas.js) desde el servidor
  const uuid=()=>crypto.randomUUID?.()||String(Date.now())+"-"+Math.random();
  let matches,match,side,data,book,player="",bin=-1,all=[],choice=null,loading=0;
  let start=0,stop=0,printing=false;
  const name=id=>db.players.find(p=>p.id===id)?.name;
  const title=m=>m.title||teamInfo(m,"A").name+" – "+teamInfo(m,"B").name;
  const date=d=>d?d.split("-").reverse().join("/"):"Sin fecha";
  const link=(m,s)=>"?id="+encodeURIComponent(m)+"&team="+s;
  let last="",known=false;
  const now=()=>JSON.stringify([match.id,side,book]);
  function persist(){                                        // abrir un partido no cuenta como cambio
    if(local||now()===last||!(known||touched(book)))return;
    last=now();known=true;
    Notas.guardar({books:{[match.id+"|"+side]:book}});
  }
  const touched=b=>!!(b.group||b.manual.length||Object.keys(b.reviews).length||
    Object.values(b.plans).some(p=>p.good||p.task||p.target||p.result));
  function roster(){
    const scope=book.group?"team:"+book.group:"match:"+match.id+":"+side;
    return db.players.filter(p=>p.scope===scope || all.some(e=>e.player===p.id));
  }
  function refreshPeople(){
    const people=roster().map(p=>option(p.id,p.name)).join("");
    $("person").innerHTML=option("","Equipo completo")+people;
    $("actor").innerHTML=option("","Sin atribuir")+people;
    if(!roster().some(p=>p.id===player))player="";
    $("person").value=player;
  }
  function currentPlan(){return book.plans[player||"team"] ||= {good:"",task:"",target:""}}
  function loadPlan(){
    const plan=currentPlan();
    for(const k of ["good","task","target"]) $(k).value=plan[k]||"";
    $("planState").textContent="Partido completo";
    showPlan();
  }
  function showPlan(){
    const p=currentPlan();
    $("printPlan").textContent=[[tr("Mantener"),p.good],[tr("Entrenar"),p.task],[tr("Comprobar"),p.target]]
      .filter(x=>x[1]).map(x=>x.join(" · ")).join("\n");
  }
  function snapshot(){
    const measure=who=>{
      const {rows,...stats}=Coach.measure(data,side,all,-1,who);
      return stats;
    };
    book.summary={...measure(""),format:data.format,strict:data.strict,unreliable:data.unreliable,
      title:title(match),id:match.id,side,group:book.group,date:book.date,
      people:Object.fromEntries([...new Set(all.map(e=>e.player).filter(Boolean))].map(id=>[id,measure(id)]))};
  }
  function history(){
    const s=book.summary;
    const older=Object.values(db.books).map(b=>b.summary).filter(h=>h && matches.some(m=>m.id===h.id) &&
      Coach.comparable(s,h) && (!player || h.people?.[player])).sort((a,b)=>b.date.localeCompare(a.date));
    const baseline=Coach.reference(older);
    $("groupName").textContent=book.group||"Sin plantilla vinculada";
    const text=[];
    let prior;
    $("checkGoal").hidden=true;
    if(!book.group || !book.date) text.push("Vincula la plantilla y la fecha en cada partido para comparar al mismo equipo, aunque cambie de lado.");
    else if(!older.length) text.push(player?"Aún no hay otro partido anterior vinculado con la misma modalidad, el mismo método de posesión y acciones de este jugador.":"Aún no hay otro partido anterior vinculado con la misma modalidad y el mismo método de posesión.");
    else {
      text.push("Partidos completos de la plantilla, por fecha. Compara los recuentos solo si la duración y la revisión son similares.");
      if(!player && baseline!=null && s.coverage>=.5 && !s.unreliable) {
        const diff=(s.share-baseline)*100;
        text.push(`Posesión frente al histórico comparable: ${diff>0?"+":""}${fmt(diff,1)} puntos.`,"Media ponderada por tiempo asignado en vídeos con cobertura ≥ 50 % y sin alerta de equipo.");
      } else if(!player) text.push("Sin tendencia de posesión fiable con la cobertura o la clasificación disponibles.");
      prior=db.books[older[0].id+"|"+older[0].side]?.plans?.[player||"team"]?.target;
      if(prior){
        text.push("Objetivo anterior · "+prior);
        const plan=currentPlan(),key=JSON.stringify([older[0].id,older[0].side,prior]);
        $("checkGoal").hidden=false;
        $("assessment").value=plan.previous===key?plan.result||"":"";
        $("assessment").onchange=()=>{
          plan.previous=key;plan.result=$("assessment").value;persist();
        };
      }
    }
    $("trend").textContent=text.join(" ");
    $("csv").onclick=()=>{
      const rows=[["Partido","Fecha","Plantilla","Lado","Jugador","Modalidad","Vídeo (s)","Posesión asignada (s)","Posesión equipo (%)","Pases confirmados","Pérdidas confirmadas","Recuperaciones confirmadas","Tiros confirmados","Pendientes","Objetivo","Evaluación del objetivo previo"].map(tr)];
      for(const h of [s,...older]){
        const a=player?h.people[player]:h;
        const plan=db.books[h.id+"|"+h.side]?.plans?.[player||"team"];
        rows.push([h.title,h.date,h.group,h.side,name(player)||"",h.format,+h.duration.toFixed(1),+h.assigned.toFixed(1),
          h.unreliable||h.share==null?"":+(h.share*100).toFixed(1),a?.passes,a?.losses,a?.recoveries,a?.shots,a?.open,plan?.target,plan?.result&&tr(plan.result)]);
      }
      const blob=new Blob([Coach.csv(rows)],{type:"text/csv;charset=utf-8"});
      const a=document.createElement("a");
      a.href=URL.createObjectURL(blob);a.download="Pizarra-historico.csv";document.body.appendChild(a);a.click();a.remove();
      setTimeout(()=>URL.revokeObjectURL(a.href),30000);
    };
    $("history").innerHTML=!older.length?"":`<table><thead><tr><th>Partido</th><th>Vídeo</th>${player?"":"<th>Cobertura</th><th>Posesión</th>"}<th>Pases</th><th>Pérdidas</th><th>Recup.</th><th>Tiros</th><th>Pend.</th></tr></thead><tbody>`+
      [s,...older].map(h=>{
        const a=player?h.people[player]:h;
        return `<tr><td><a href="${link(h.id,h.side)}${player?"&player="+encodeURIComponent(player):""}">${date(h.date)} · ${esc(h.title)}</a></td><td>${mmss(h.duration)}</td>${player?"":"<td>"+pct(h.coverage)+"</td><td>"+(h.unreliable?"—":pct(h.share))+"</td>"}`+
        ["passes","losses","recoveries","shots","open"].map(k=>"<td>"+(a?.[k]??"—")+"</td>").join("")+"</tr>";
      }).join("")+"</tbody></table>";
  }
  const card=(label,value,info)=>`<article>${label}<strong>${value}</strong><small>${info}</small></article>`;
  function breakdown(s){
    $("block").hidden=!!player;
    $("detail").classList.toggle("personal",!!player);
    $("phase").innerHTML=s.phase.map((phase,i)=>{
      const [width,depth]=phase.values;
      return `<div class="phase"><strong>${i?"Con balón rival":"Con balón propio"}</strong><small>${mmss(phase.seconds)} observados</small></div>`+
        [width,depth].map((x,j)=>`<div class="meter"><span>${j?"Fondo":"Ancho"}</span><div><i style="width:${Math.min(100,(x||0)*100/data.field[j])}%"></i></div><b>${x==null?"—":fmt(x,1)+" m"}</b></div>`).join("");
    }).join("");
    const types=Object.keys(labels).filter(t=>["pass","turnover","recovery","shot"].includes(t)||s.rows.some(e=>e.type===t));
    $("counts").innerHTML='<div class="tally"><span>Acción</span><span>Pendientes</span><span>Confirmadas</span></div>'+types.map(t=>{
      const group=s.rows.filter(e=>e.type===t);
      return `<button class="tally" data-type="${t}"><span>${labels[t]}</span><span>${group.filter(e=>e.status==="open").length}</span><strong>${group.filter(e=>e.status==="yes").length}</strong></button>`;
    }).join("")+'<p>Los ceros indican ausencia de registros. Las acciones descartadas se excluyen.</p>';
    for(const btn of $("counts").querySelectorAll("button")) btn.onclick=()=>{
      $("filter").value=btn.dataset.type;select(null);$("filter").scrollIntoView({block:"center"});
    };
  }
  function training(s){
    const [attack,defense]=s.phase.map(x=>x.values[0]);
    const usable=!player && attack!=null && defense!=null;
    $("suggestion").hidden=!usable;
    if(!usable)return;
    const narrow=attack<defense;
    $("question").textContent=narrow?"¿Hay una salida por fuera al recuperar?":"¿Se conserva un apoyo interior al abrir el campo?";
    $("reason").textContent=(narrow?`En las secuencias medidas, el bloque visible con balón ocupa ${fmt(Math.abs(attack-defense),1)} m menos de ancho que con balón rival. `:
      `En las secuencias medidas, el bloque visible con balón ocupa ${fmt(Math.abs(attack-defense),1)} m más de ancho que con balón rival. `)+
      "Comprueba en el vídeo si faltan jugadores fuera de plano antes de interpretarlo.";
    $("exercise").onclick=()=>{
      if(($("task").value||$("target").value)&&!confirm("¿Sustituir el ejercicio y el objetivo de este partido?"))return;
      $("task").value=tr(narrow?"Juego de posición 4 contra 4 con dos apoyos exteriores. Al recuperar, ofrecer una salida por banda y otra interior.":
        "Juego 4 contra 4 con dos comodines. Tras abrir a banda, un compañero ofrece apoyo por dentro antes del siguiente control.");
      $("target").value=tr(narrow?"Revisar diez recuperaciones con ambas bandas visibles y contar en cuántas aparecen dos líneas de pase.":
        "Revisar diez recepciones en banda y contar en cuántas el receptor tiene un apoyo interior al controlar.");
      for(const id of ["task","target"])$(id).oninput();
    };
  }
  function draw(){
    const s=Coach.measure(data,side,all,bin,player);
    const team=teamInfo(match,side).name;
    $("heading").textContent=player?name(player):team;
    $("kind").textContent="PIZARRA   /   "+(player?"INFORME INDIVIDUAL":"CUADERNO TÉCNICO")+"   /   "+data.format.toUpperCase();
    $("subtitle").textContent=[player?team:"",title(match),date(book.date),mmss(s.first/data.fps)+" – "+mmss(s.end/data.fps)].filter(Boolean).join("   ·   ");
    $("link").textContent=book.group?"Editar vínculo":"Vincular al histórico";
    $("metrics").innerHTML=player?
      card("Acciones revisadas",s.accepted,"Confirmadas para este jugador")+card("Pases",s.passes,"Completados y confirmados")+
      card("Pérdidas",s.losses,"Atribuidas por el técnico")+card("Recuperaciones / tiros",s.recoveries+" / "+s.shots,"Acciones confirmadas"):
      card("Posesión estimada",data.unreliable?"—":pct(s.share),data.unreliable?"Equipaciones poco fiables":`${mmss(s.assigned)} asignados de ${mmss(s.duration)}`)+
      card("Balón detectado",pct(s.ball),"Fotogramas con detección")+
      card("Ancho / fondo",s.shapeSeconds>=5&&!data.unreliable?fmt(s.breadth,1)+" / "+fmt(s.depth,1):"—",`Metros del bloque visible · ${mmss(s.shapeSeconds)} con datos`)+
      card("Pases / pérdidas",s.passes+" / "+s.losses,`Confirmados · ${s.open} por revisar`);
    $("bins").innerHTML=data.bins.map((b,i)=>{
      const rows=all.filter(e=>e.frame>=b.first&&e.frame<b.end&&(!player||e.player===player)&&e.status!=="no");
      const a=100*b[side]/(b.end-b.first),r=100*b[side==="A"?"B":"A"]/(b.end-b.first);
      const desc=`${mmss(b.first/data.fps)} · ${rows.length} ${rows.length===1?"jugada":"jugadas"} · ${fmt(a+r)} % asignado`;
      return `<button title="${desc}" aria-label="${desc}" aria-pressed="${i===bin}" data-bin="${i}" class="${i===bin?"active":""}"><i><b style="height:${a}%"></b><b style="height:${r}%"></b></i>${mmss(b.first/data.fps)}</button>`;
    }).join("");
    $("quality").textContent=(player?"Contexto colectivo. ":"")+`Posesión asignada en el ${pct(s.coverage)} del tramo. `+
      (data.unreliable?"La clasificación de equipos es dudosa. Verifica los colores en el vídeo. ":"")+
      (s.coverage<.5?"Menos de la mitad del tiempo tiene dueño. Evita extrapolar. ":"")+
      (data.strict?"Se exige evidencia reciente del balón.":"Análisis anterior sin filtro de evidencia reciente.");
    $("prompt").textContent=s.losses?
      "Revisa las pérdidas confirmadas. Detén el vídeo antes del control y busca un apoyo por dentro y otro por fuera. Ensaya la salida en un 4 contra 2.":
      s.passes?"Elige un pase confirmado. Observa si el pasador vuelve a ofrecer una línea de pase y ensaya la secuencia en triángulo.":
      s.recoveries?"Revisa la primera decisión tras recuperar. Ensaya una salida con dos apoyos a distinta altura.":
      s.shots?"Antes del tiro, pausa la imagen y compara las opciones de remate y pase atrás.":
      "Marca una acción que quieras repetir y otra que quieras corregir. Anota una consigna observable para el próximo partido.";
    training(s);breakdown(s);history();
    drawList(s);
  }
  function filtered(s){
    const type=$("filter").value;
    return s.rows.filter(e=>printing?e.status==="yes":!type||e.status===type||e.type===type);
  }
  function drawList(s=Coach.measure(data,side,all,bin,player)){
    const list=filtered(s);
    $("amount").textContent=printing?`· ${list.length} confirmadas`:`· ${list.length}`;
    $("plays").innerHTML=list.map((e,i)=>{
      const note=[name(e.player),e.note].filter(Boolean).join(" · ");
      const source=e.source==="manual"?"Marcada a mano":reasons[e.reason]||"Propuesta automática";
      return `<button class="play ${choice?.key===e.key?"active":""} ${e.status==="yes"?"confirmed":""}" data-event="${i}"><time>${mmss(e.frame/data.fps)}</time><span>${labels[e.type]}<small>${esc(note||source)}</small></span><em class="${e.status}">${status[e.status]}</em></button>`;
    }).join("")||"<p>"+(printing?"Sin jugadas confirmadas en esta selección.":player?"Sin jugadas para este jugador. Vuelve al equipo para asignarlas.":"No hay jugadas con este filtro. Puedes marcar una en el vídeo.")+"</p>";
    $("reviewNote").textContent=`${s.accepted} confirmadas · ${s.open} pendientes.`+" Un cero indica que aún no hay acciones confirmadas de ese tipo.";
    for(const button of $("plays").querySelectorAll("button")) button.onclick=()=>select(list[+button.dataset.event],true);
  }
  function jump(t,play){
    media.pause();
    media.currentTime=Math.max(0,t);
    if(play)media.play().catch(()=>{$("message").textContent="Pulsa reproducir en el vídeo para empezar."});
  }
  function select(e,play=false){
    choice=e;
    $("judge").hidden=!e;
    $("repeat").disabled=!e;
    $("clip").textContent=e?mmss(e.frame/data.fps)+" · "+labels[e.type]+" · "+status[e.status]:"Selecciona una jugada o marca una nueva";
    if(e){
      $("actor").value=e.player||"";
      $("remark").value=e.note||"";
      start=Math.max(0,(e.start??e.frame)/data.fps-(e.start==null?4:2));
      stop=(e.frame/data.fps)+3;
      if(play)jump(start,true);
    }
    drawList();
  }
  function reload(){
    const votes=db.reviews[match.id]||{};
    if(Coach.recolocar(data,side,book,votes))last="";         // las acciones se movieron al volver a analizar
    all=Coach.events(data,side,book,votes);
    refreshPeople();snapshot();persist();draw();
  }
  function save(status){
    if(!choice)return;
    const patch={status,player:$("actor").value,note:$("remark").value.trim()};
    if(choice.source==="manual")Object.assign(book.manual.find(e=>e.key===choice.key),patch);
    else book.reviews[choice.key]=patch;
    if(choice.source==="auto"&&choice.type==="pass"){
      patch.synced=status==="yes"?1:status==="no"?2:0;
      const v={[choice.legacy]:patch.synced};
      db.reviews[match.id]={...db.reviews[match.id],...v};
      if(!local)Notas.guardar({reviews:{[match.id]:v}});
    }
    media.pause();reload();select(all.find(e=>e.key===choice.key));
  }
  function changeSide(k,who=""){
    media.pause();side=k;player=who;bin=-1;choice=null;$("filter").value="";
    $("side").value=side;
    known=!!db.books[match.id+"|"+side];
    book=db.books[match.id+"|"+side] ||= {manual:[],reviews:{},plans:{},group:"",date:match.date?.slice(0,10)||""};
    last=known?now():"";
    reload();loadPlan();select(null);
  }
  async function load(id,k,who){
    const version=++loading;
    $("content").hidden=true;$("message").textContent="Preparando análisis…";media.pause();
    try{
      const m=matches.find(x=>x.id===id)||matches[0];
      if(!m)throw Error("No hay partidos analizados todavía.");
      const summary=local?local.find(x=>x[0].id===m.id)[1]:Coach.summarize(applyTrackRoles(await api("data/"+encodeURIComponent(m.id)+".json"),m),m);
      if(loading!==version)return;
      match=m;data=summary;
      $("game").value=m.id;
      $("side").innerHTML=["A","B"].map(key=>option(key,teamInfo(m,key).name+" · "+key)).join("");
      media.src="data/"+encodeURIComponent(m.id)+".mp4";
      if(!local)matchNav(m.id,"evolucion");
      changeSide(["A","B"].includes(k)?k:m.our==="B"?"B":"A",who);
      $("message").textContent="";$("content").hidden=false;
    }catch(e){if(version===loading)$("message").textContent=`No se pudo abrir el partido. ${e.message}`}
  }
  function scope(i){
    bin=i;$("filter").value="";
    select(null);draw();
    jump(i<0?0:data.bins[i].first/data.fps,false);
  }
  $("game").onchange=()=>load($("game").value);
  $("side").onchange=()=>changeSide($("side").value);
  $("person").onchange=()=>{player=$("person").value;loadPlan();scope(-1)};
  $("filter").onchange=()=>select(null);
  $("bins").onclick=e=>{const b=e.target.closest("[data-bin]");if(b)scope(bin===+b.dataset.bin?-1:+b.dataset.bin)};
  $("all").onclick=()=>scope(-1);
  $("repeat").onclick=()=>jump(start,true);
  media.ontimeupdate=()=>{if(choice && !media.paused && media.currentTime>=stop && media.currentTime<stop+.7)media.pause()};
  media.onerror=()=>{$("message").textContent="Vídeo no disponible. Las estadísticas y notas siguen accesibles."};
  ["yes","no","reset"].forEach(id=>$(id).onclick=()=>save(id==="reset"?"open":id));
  $("addPlayer").onclick=()=>{
    const value=prompt("Nombre o alias único del jugador en la plantilla")?.trim().slice(0,60);
    if(!value)return;
    const duplicate=roster().find(p=>p.name.toLowerCase()===value.toLowerCase());
    if(duplicate){$("actor").value=duplicate.id;return}
    const p={id:uuid(),name:value,scope:book.group?"team:"+book.group:"match:"+match.id+":"+side};
    db.players.push(p);if(!local)Notas.guardar({players:[p]});refreshPeople();$("actor").value=p.id;
  };
  $("link").onclick=()=>{
    $("squad").value=book.group;$("day").value=book.date;
    $("squads").innerHTML=[...new Set(Object.values(db.books).map(b=>b.group).filter(Boolean))].map(s=>option(s,s)).join("");
    $("settings").showModal();
  };
  $("cancel").onclick=()=>$("settings").close();
  $("setup").onsubmit=e=>{
    e.preventDefault();
    const group=$("squad").value.trim();
    if(group&&db.books[match.id+"|"+(side==="A"?"B":"A")]?.group===group){alert("Esta plantilla ya está vinculada al rival.");return}
    if(group && !book.group){
      for(const p of db.players.filter(p=>p.scope==="match:"+match.id+":"+side)){
        if(!db.players.some(q=>q.scope==="team:"+group && q.name.toLowerCase()===p.name.toLowerCase()))p.scope="team:"+group;
      }
    }
    if(!local)Notas.guardar({players:db.players});            // pueden haber pasado a la plantilla
    book.group=group;book.date=$("day").value;
    $("settings").close();reload();loadPlan();select(null);
  };
  $("actionType").innerHTML=Object.entries(labels).map(([v,t])=>option(v,t)).join("");
  $("mark").onclick=()=>{media.pause();$("stamp").value=mmss(media.currentTime);$("manual").showModal()};
  $("cancelAction").onclick=()=>$("manual").close();
  $("newAction").onsubmit=e=>{
    e.preventDefault();
    const [m,s]=$("stamp").value.split(":").map(Number);
    const frame=Math.round((m*60+s)*data.fps);
    if(!(frame>=0 && frame<data.n)){alert("El instante queda fuera del vídeo.");return}
    const item={key:uuid(),frame,team:side,type:$("actionType").value,status:"open",source:"manual",player};
    book.manual.push(item);$("manual").close();bin=-1;$("filter").value="";reload();select(item,true);
  };
  for(const key of ["good","task","target"])$(key).oninput=()=>{
    currentPlan()[key]=$(key).value;showPlan();persist();
  };
  $("print").onclick=()=>{media.pause();window.print()};
  window.addEventListener("beforeprint",()=>{if(data){printing=true;drawList()}});
  window.addEventListener("afterprint",()=>{if(data){printing=false;drawList()}});
  if(!local)renderTopbar("match",[{text:"Partidos",href:"index.html"},{text:"Cuaderno técnico"}]);
  else document.querySelector(".topbar").hidden=true;
  try{
    matches=(local?local.map(x=>x[0]):await api("/api/matches")).filter(x=>x.status==="ready");
    if(!local){
      db=await Notas.cargar(matches);
      Notas.escucha(e=>{
        $("planState").textContent=e==="ok"?"Guardado con el partido":Notas.texto(e);
        $("warning").textContent=e.startsWith("sin-")?Notas.texto(e):"";
      });
    }
    $("game").innerHTML=matches.map(m=>option(m.id,title(m))).join("");
    await load(qs("id"),qs("team"),qs("player")||"");
  }catch(e){$("message").textContent=`No se pudo abrir la biblioteca. ${e.message}`}
})();
