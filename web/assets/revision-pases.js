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
    pintarOpciones(item);
  }
  // Opciones de pase (analytics/opciones_pase.py): se piden una vez, al abrir la revisión
  let opc = null;
  const nombre = lab => state.match.players?.[lab] || lab;
  function pintarOpciones(item) {
    const caja = get("prOpciones");
    const fila = opc?.pases?.find(r => r.frame === item.e.frame && r.de === state.data.tracks[item.e.src]?.label);
    caja.hidden = !fila;
    if (!fila) return;
    const [L, W] = opc.campo, svg = get("prCampo"), pct = p => Math.round(100*p) + " %";
    svg.setAttribute("viewBox", `-2 -2 ${L+4} ${W+4}`);
    const col = p => `hsl(${Math.round(120*p)} 85% 55%)`;
    let h = `<rect class="linea" x="0" y="0" width="${L}" height="${W}"/><line class="linea" x1="${L/2}" y1="0" x2="${L/2}" y2="${W}"/>` +
      `<rect class="linea" x="${L-16.5}" y="${W/2-20.16}" width="16.5" height="40.32"/><rect class="linea" x="0" y="${W/2-20.16}" width="16.5" height="40.32"/>`;
    for (const o of fila.opciones) {
      const mejor = fila.mejor && o.a === fila.mejor.a;
      h += `<line class="opc${mejor ? " mejor" : ""}" x1="${fila.ox}" y1="${fila.oy}" x2="${o.x}" y2="${o.y}" stroke="${col(o.p)}"/>` +
        `<circle cx="${o.x}" cy="${o.y}" r="1.2" fill="${col(o.p)}"/><text x="${o.x+1.6}" y="${o.y-1}">${esc(nombre(o.a))} ${pct(o.p)}</text>`;
    }
    for (const [x, y] of fila.rivales || []) h += `<circle cx="${x}" cy="${y}" r="1.1" fill="#ef4444" stroke="#0b1410" stroke-width=".3"/>`;
    h += `<line class="opc" x1="${fila.ox}" y1="${fila.oy}" x2="${fila.dx}" y2="${fila.dy}" stroke="#f8fafc" stroke-width=".5"/>` +
      `<circle cx="${fila.ox}" cy="${fila.oy}" r="1.5" fill="#f8fafc"/>`;
    svg.innerHTML = h;
    const elegida = fila.opciones.find(o => o.a === fila.a), T = window.t || String;
    const partes = [fila.tipo === "turnover" ? T(`Pase perdido: llegaba con un ${pct(fila.p_elegida)}.`)
      : T("Elegido:") + " " + nombre(fila.a) + " " + T(`(llegaba con un ${pct(fila.p_elegida)}).`)];
    if (fila.mejor && fila.mejor.a !== fila.a)
      partes.push(T("Opción de más valor:") + " " + nombre(fila.mejor.a) + " " + T(`(${pct(fila.mejor.p)}).`));
    else if (fila.mejor) partes.push(T("Era la opción de más valor."));
    partes.push(T(`${fila.vistos.companeros} compañeros y ${fila.vistos.rivales} rivales a la vista.`));
    get("prOpcTexto").textContent = partes.join(" ");
  }
  function esc(x) { return String(x).replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"})[c]); }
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
    // si falla (el servidor aún calcula, o se cortó), no se guarda nada: se vuelve a pedir al abrir otra vez
    if (!opc) fetch(`/api/matches/${encodeURIComponent(state.id)}/opciones`).then(r => r.ok ? r.json() : null)
      .then(d => { if (d?.pases?.length) { opc = d; if (dialog.open) refresh(); } }).catch(() => {});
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
