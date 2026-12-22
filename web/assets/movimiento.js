// Análisis del movimiento (experimental): lanza el análisis de un tramo corto y lista los informes del partido.
const el = (id) => document.getElementById(id);
const q = new URLSearchParams(location.search);
const mid = q.get("id");
const t = Math.max(0, parseFloat(q.get("t") || "0") || 0);
const box = (q.get("box") || "").split(",").map(Number).filter((v) => Number.isFinite(v));

renderTopbar("match", [{ text: "Partido", href: `partido.html?id=${encodeURIComponent(mid || "")}` }, { text: "Movimiento (experimental)" }]);
el("inicio").value = t.toFixed(1);                      // el recuadro del jugador es el de este instante
el("fin").value = (t + 6).toFixed(1);
// el recuadro solo vale en el instante en que se eligió: si cambia el inicio, se analiza a la persona más grande
const conCaja = () => box.length === 4 && Math.abs(parseFloat(el("inicio").value) - t) < 0.3;
function textoJugador() {
  el("jugador").textContent = conCaja()
    ? "Jugador: el seleccionado en el partido (su recuadro en el instante elegido)."
    : box.length === 4
      ? "Jugador: la persona más grande al principio del tramo (el seleccionado solo se reconoce si el tramo empieza en su instante)."
      : "Jugador: la persona más grande al principio del tramo (selecciona uno en el partido para elegirlo).";
}
textoJugador();
el("inicio").addEventListener("input", textoJugador);

function estado(txt, error = false) {
  el("estado").textContent = txt;
  el("estado").classList.toggle("error", error);
}

async function modelos() {
  const st = await api("/api/models").catch(() => null);
  const ok = st?.items?.find((i) => i.id === "movimiento")?.ok;
  const dl = st?.download;
  el("faltanModelos").hidden = !!ok;
  el("analizar").disabled = !ok;
  if (dl?.running && dl.group === "movimiento") {
    el("estadoModelos").textContent = `Descargando… ${Math.round(100 * (dl.done || 0) / Math.max(1, dl.total || 1))} %`;
    setTimeout(modelos, 1500);
  } else if (dl?.error && dl.group === "movimiento") {
    el("estadoModelos").textContent = dl.error;
  }
  return ok;
}

el("descargar").addEventListener("click", async () => {
  try { await api("/api/models/download/movimiento", { method: "POST" }); } catch (e) { el("estadoModelos").textContent = e.message; }
  setTimeout(modelos, 500);
});

let seguir = false;
async function refrescar() {
  if (!mid) return;
  const r = await api(`/api/movimiento/${encodeURIComponent(mid)}`).catch(() => null);
  if (!r) {                                               // fallo pasajero: se vuelve a preguntar si seguía analizando
    if (seguir) setTimeout(refrescar, 3000);
    return;
  }
  const ul = el("informes");
  ul.innerHTML = r.reports.length ? r.reports.slice().reverse().map((x) => {
    const tr = x.tramo || {};
    const tramo = tr.inicio_s != null && tr.fin_s != null ? `${Number(tr.inicio_s).toFixed(1)}–${Number(tr.fin_s).toFixed(1)} s`
      : tr.inicio_s != null ? `desde ${Number(tr.inicio_s).toFixed(1)} s` : x.name;
    return `<li><a class="btn" href="${esc(x.url)}">Abrir informe</a><span class="mono">${esc(tramo)}</span>`
      + (x.avisos ? `<span class="small muted">${x.avisos} aviso${x.avisos > 1 ? "s" : ""} de calidad</span>` : "") + "</li>";
  }).join("") : '<li class="muted">Ninguno todavía.</li>';
  const job = r.job || {};
  if (job.running && job.id === mid) {
    estado("Analizando el tramo… (unos segundos por cada segundo de vídeo)");
    seguir = true;
  } else if (seguir) {
    seguir = false;
    el("analizar").disabled = false;
    if (job.error) estado(`No se pudo analizar: ${job.error}`, true);
    else estado("Listo. El informe nuevo está arriba en la lista.");
  }
  if (seguir) setTimeout(refrescar, 1500);
}

el("analizar").addEventListener("click", async () => {
  const start = parseFloat(el("inicio").value), end = parseFloat(el("fin").value);
  if (!(end > start) || end - start > 20) return estado("Elige un tramo de hasta 20 s (el final después del inicio).", true);
  el("analizar").disabled = true;
  try {
    await api("/api/movimiento", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ id: mid, start, end, box: conCaja() ? box : null }),
    });
    seguir = true;
    estado("Analizando el tramo…");
    setTimeout(refrescar, 800);
  } catch (e) {
    el("analizar").disabled = false;
    estado(e.message, true);
  }
});

(async () => {
  if (!mid) { estado("Abre esta página desde un partido (botón «Movimiento»).", true); el("analizar").disabled = true; return; }
  const m = await api("/api/matches").then((ms) => ms.find((x) => x.id === mid)).catch(() => null);
  el("partido").textContent = m ? (m.title || m.name || mid) : mid;
  await modelos();
  refrescar();
})();
