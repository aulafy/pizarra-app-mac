// Resumen en vídeo del partido (POST/GET /api/matches/<id>/resumen → tools/resumen_auto.py)
(() => {
  const id = new URLSearchParams(location.search).get("id");
  const $ = (x) => document.getElementById(x);
  if (!id || !$("resumenCard")) return;
  const base = `/api/matches/${encodeURIComponent(id)}/resumen`;
  let timer = null, players = [];
  const jug = () => $("resJug").value;
  const opts = () => ({ duracion: +$("resDur").value, tactico: $("resTac").checked, jugador: jug() || null });

  function show(st) {
    clearTimeout(timer);
    const gen = st.state === "generando";
    $("resGen").disabled = gen;
    $("resGen").textContent = st.state === "listo" ? "Regenerar resumen" : "Generar resumen";
    $("resProg").hidden = !gen;
    $("resProg").value = st.progress || 0;
    $("resState").textContent = gen ? `Generando… ${(st.log || []).slice(-1)[0] || ""}`
      : st.state === "error" ? `Error: ${st.error || ""}` : st.state === "listo" ? "Listo" : "";
    if (st.state === "listo" && st.url) {
      $("resOut").hidden = false;
      if ($("resVideo").getAttribute("src") !== st.url) $("resVideo").src = st.url;
      $("resDl").href = st.url;
      $("resDl").setAttribute("download", st.url.split("/").pop().split("?")[0]);
    } else if (!gen) $("resOut").hidden = true;
    if (gen) timer = setTimeout(refresh, 1500);
  }

  async function refresh() {
    try {
      const r = await pedir(`${base}?jugador=${encodeURIComponent(jug())}`);
      const st = await r.json();
      if (!players.length && st.players) {
        players = st.players;
        for (const p of players) {
          const o = document.createElement("option");
          o.value = p.label;
          const t = p.seconds >= 60 ? `${Math.round(p.seconds / 60)} min` : `${p.seconds} s`;
          o.textContent = p.confirmed ? `${p.name} (${p.label}) · ${t}` : p.dorsal ? `${p.dorsal} (${p.label}) · dorsal leído · ${t}` : `${p.label} · sin confirmar · ${t}`;
          $("resJug").appendChild(o);
        }
      }
      show(st);
    } catch (e) { $("resState").textContent = `Error: ${e.message}`; }
  }

  $("resGen").onclick = async () => {
    let r;
    try { r = await pedir(base, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(opts()) }); }
    catch (e) { $("resState").textContent = `Error: ${e.message}`; return; }
    $("resOut").hidden = true; $("resVideo").removeAttribute("src");
    show(await r.json());
  };
  $("resList").onclick = async () => {
    $("resLines").hidden = false; $("resLines").textContent = "Eligiendo jugadas…";
    try {
      const r = await pedir(base, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ ...opts(), lista: true }) });
      $("resLines").textContent = (await r.json()).lines.join("\n");
    } catch (e) { $("resLines").textContent = `Error: ${e.message}`; }
  };
  $("resJug").onchange = () => {
    const p = players.find((x) => x.label === jug());
    $("resNote").style.color = p && !p.confirmed ? "var(--warn, #c80)" : "";
    $("resLines").hidden = true;
    refresh();
  };
  refresh();
})();
