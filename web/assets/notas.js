"use strict";
// Cuaderno del entrenador y revisión de pases: se guardan con los partidos (PUT /api/cuaderno), no en el navegador.
// En el navegador solo queda lo que aún no ha confirmado el servidor, y se reintenta hasta que lo confirma.
const Notas = (() => {
  const PEND = "pizarra.notas.pendientes", V1 = "pizarra.cuaderno.v1", R1 = "pizarra.review.v1.";
  const vacio = () => ({ books: {}, players: [], reviews: {} });
  const leer = (k) => { try { return JSON.parse(localStorage.getItem(k)); } catch { return null; } };
  const hay = (c) => Object.keys(c.books).length + c.players.length + Object.keys(c.reviews).length > 0;
  let pend = { ...vacio(), ...leer(PEND) }, timer = null, enviando = false, espera = 2000;
  const oyentes = new Set();
  let estado = "ok";                                       // ok · guardando · sin-guardar · sin-servidor
  const avisa = (e) => { estado = e; for (const f of oyentes) f(e); };

  function unir(dst, src) {
    Object.assign(dst.books, src.books);
    const ids = new Map(dst.players.map((p) => [p.id, p]));
    for (const p of src.players || []) ids.set(p.id, p);
    dst.players = [...ids.values()];
    for (const [m, v] of Object.entries(src.reviews || {})) dst.reviews[m] = { ...dst.reviews[m], ...v };
    return dst;
  }
  function apunta() {
    try { if (hay(pend)) localStorage.setItem(PEND, JSON.stringify(pend)); else localStorage.removeItem(PEND); return true; }
    catch { return false; }
  }
  async function enviar() {
    clearTimeout(timer);
    if (enviando || !hay(pend)) return;
    enviando = true;
    const lote = pend; pend = vacio();
    let r = null;
    try {
      r = await fetch("/api/cuaderno", { method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify(lote) });
    } catch { /* servidor parado: se reintenta */ }
    enviando = false;
    if (r?.ok) {
      espera = 2000; apunta();
      if (hay(pend)) return enviar();
      return avisa("ok");
    }
    pend = unir(lote, pend);                               // lo escrito mientras tanto manda
    avisa(apunta() ? "sin-servidor" : "sin-guardar");
    timer = setTimeout(enviar, espera); espera = Math.min(30000, espera * 2);
  }
  function guardar(cambio) {
    pend = unir(pend, JSON.parse(JSON.stringify({ ...vacio(), ...cambio })));
    avisa(apunta() ? "guardando" : "sin-guardar");
    clearTimeout(timer); timer = setTimeout(enviar, 400);
  }
  // Lo guardado, con lo pendiente encima y lo que antes solo estaba en este navegador (versión 1), que se sube una vez
  async function cargar(partidos = []) {
    const r = await fetch("/api/cuaderno");
    if (!r.ok) throw new Error(await r.text());
    const db = unir(vacio(), await r.json()), ids = new Set(partidos.map((m) => m.id)), nuevo = vacio();
    const viejo = leer(V1);
    for (const [k, b] of Object.entries(viejo?.books || {})) if (!db.books[k] && ids.has(k.split("|")[0])) nuevo.books[k] = b;
    if (Object.keys(nuevo.books).length) {
      const ya = new Set(db.players.map((p) => p.id));
      nuevo.players = (viejo.players || []).filter((p) => !ya.has(p.id));
    }
    for (const id of ids) { const v = leer(R1 + id); if (v && Object.keys(v).length && !db.reviews[id]) nuevo.reviews[id] = v; }
    unir(db, pend);
    if (hay(nuevo)) { unir(db, nuevo); guardar(nuevo); } else if (hay(pend)) enviar();
    return db;
  }
  function olvidar(id) {                                    // al borrar un partido, también su rastro en el navegador
    for (const k of Object.keys(pend.books)) if (k.split("|")[0] === id) delete pend.books[k];
    delete pend.reviews[id]; apunta();
    try {
      localStorage.removeItem("pizarra.identity." + id);
      localStorage.removeItem(R1 + id); localStorage.removeItem("pizarra.review." + id);
      const v = leer(V1);
      if (v?.books) { for (const k of Object.keys(v.books)) if (k.split("|")[0] === id) delete v.books[k]; localStorage.setItem(V1, JSON.stringify(v)); }
    } catch { /* sin almacenamiento */ }
  }
  if (typeof window !== "undefined" && window.addEventListener) {
    window.addEventListener("pagehide", () => { if (hay(pend)) { apunta(); fetch("/api/cuaderno", { method: "PUT", keepalive: true, headers: { "Content-Type": "application/json" }, body: JSON.stringify(pend) }).catch(() => {}); } });
    window.addEventListener("online", enviar);
  }
  const TEXTO = { ok: "Guardado", guardando: "Guardando…", "sin-servidor": "Pizarra no responde. Se guardará solo en cuanto vuelva.",
    "sin-guardar": "No se puede guardar. No cierres esta página." };
  return { cargar, guardar, enviar, olvidar, escucha: (f) => { oyentes.add(f); f(estado); }, texto: (e) => TEXTO[e] };
})();
if (typeof module !== "undefined") module.exports = Notas;
