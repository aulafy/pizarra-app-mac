"use strict";

// Se ejecuta antes de rellenar cajas ausentes para contar solo detecciones.
function passSamples(data) {
  const fps = data.meta.fps, radius = Math.round(.2 * fps);
  function count(frame, player) {
    if (frame == null || player == null) return null;
    let n = 0;
    for (let f = Math.max(0, frame-radius); f <= frame+radius; f++) {
      if (data.ball[f]?.[4] && data.boxes[f]?.some(b => b[0] === player)) n++;
    }
    return n;
  }
  return (data.eventsAll || data.events).filter(e => e.type === "pass").map(e => {
    const start = Number.isFinite(e.release_s) && e.release_s >= 0 && Math.round(e.release_s*fps) <= e.frame
      ? Math.round(e.release_s*fps) : null;
    const key = [e.frame, start, data.tracks[e.src]?.label, data.tracks[e.dst]?.label].join("/");
    return {e, key, start, a:count(start,e.src), b:count(e.frame,e.dst)};
  });
}

function setupPassReview(state, main, nameAt, mmss, saved = {}, onVotes = () => {}) {
  const get = id => document.getElementById(id);
  const dialog = get("passReview"), media = get("prVideo"), open = get("reviewOpen");
  function participant(track, frame) {
    if (!track) return "Sin identificar";
    const [label, sure] = frame == null ? [state.match.players?.[track.label],true] : nameAt(track,frame);
    if (!label) return track.label + " (ID)";
    return label + (sure ? "" : " ?");
  }
  const all = passSamples(state.data), fps = state.data.meta.fps;
  open.textContent = `Revisar pases (${all.length})`;
  if (!all.length) return;
  open.disabled = false;
  const votes = [...get("prVotes").children], filters = [...get("prFilters").children];
  let list = all, filter = 0, index = 0, from = 0, to = 0;
  Notas.escucha(e => get("prNote").textContent = "Un pase marcado como «Otra acción» sale del recuento. " +
    (e === "ok" ? "Las valoraciones se guardan con el partido." : Notas.texto(e)));
  const vote = item => votes[saved[item.key]] ? saved[item.key] : 0;
  const matches = (item,i) => i === 0 || (i === 1 ? !item.a || !item.b : !vote(item));
  function refresh() {
    media.pause();
    list = all.filter(item => matches(item, filter));
    index = Math.max(0, Math.min(index, list.length-1));
    get("prCount").textContent = `${all.filter(vote).length} de ${all.length} revisados`;
    filters.forEach((btn,i) => {
      btn.textContent = btn.dataset.label + " (" + all.filter(item => matches(item,i)).length + ")";
      btn.setAttribute("aria-pressed", i === filter);
    });
    get("prContent").hidden = !list.length;
    get("prEmpty").hidden = !!list.length;
    if (!list.length) return;
    const item = list[index], {e,start,a,b} = item;
    from = Math.max(0, start == null ? e.frame/fps-4 : start/fps-1);
    to = e.frame/fps+1;
    media.currentTime = from;
    get("prPrev").disabled = index === 0;
    get("prNext").disabled = index === list.length-1;
    get("prLabel").textContent = (index+1)+"/"+list.length+" · "+mmss(e.frame/fps)+" · "+
      participant(state.data.tracks[e.src],start)+" → "+participant(state.data.tracks[e.dst],e.frame);
    get("prInfo").textContent = `Salida ${a ?? "sin datos"} · Recepción ${b ?? "sin datos"}. Fotogramas con jugador y balón detectados a ±0,2 s. No confirman contacto.`;
    votes.forEach((btn,i) => btn.setAttribute("aria-pressed", i === vote(item)));
  }
  filters.forEach((btn,i) => {
    btn.dataset.label = btn.textContent;
    btn.onclick = () => { filter = i; index = 0; refresh(); };
  });
  votes.forEach((btn,i) => btn.onclick = () => {
    const key = list[index].key;
    saved[key] = i;
    Notas.guardar({ reviews: { [state.id]: { [key]: i } } });
    onVotes();
    refresh();
  });
  open.onclick = () => {
    main.pause();
    if (!media.src) media.src = main.currentSrc || main.src;
    dialog.showModal();
    refresh();
  };
  get("prClose").onclick = () => dialog.close();
  dialog.onclose = () => media.pause();
  get("prNext").onclick = () => { index++; refresh(); };
  get("prPrev").onclick = () => { index--; refresh(); };
  function replay(rate) {
    media.currentTime = from;
    media.playbackRate = rate;
    media.play().catch(() => { get("prInfo").textContent = "No se pudo reproducir el vídeo."; });
  }
  media.onplay = () => { if (media.currentTime >= to || media.currentTime < from-.05) media.currentTime = from; };
  media.ontimeupdate = () => { if (!media.paused && media.currentTime >= to) media.pause(); };
  get("prSlow").onclick = () => replay(.5);
  get("prPlay").onclick = () => replay(1);
  get("prSave").onclick = () => {
    // como el resto de exportaciones: «;» y coma decimal en español, para que Excel lo abra en columnas (coach.js)
    const rows = [(window.t || ((s) => s))("frame,salida_s,origen,destino,muestras_salida,muestras_recepcion,valoracion").split(",")];
    for (const item of all) {
      const {e,a,b} = item;
      rows.push([e.frame,e.release_s,state.data.tracks[e.src]?.label,state.data.tracks[e.dst]?.label,
        a,b,votes[vote(item)].textContent]);
    }
    const link = document.createElement("a");
    link.href = URL.createObjectURL(new Blob([Coach.csv(rows)], {type:"text/csv;charset=utf-8"}));
    link.download = "pases-"+state.id+".csv";
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href),3000);
  };
}
