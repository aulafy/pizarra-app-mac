// Receptor de informes anónimos de Pizarra (Cloudflare Workers, plan gratuito).
// La app envía por POST el JSON del informe (calidad, evaluación federada o GPS). Aquí solo se aceptan informes con
// la forma esperada, pequeños y sin textos libres largos; se guardan en KV por report_id. No se guarda la IP.
// GET /export?key=CLAVE devuelve todos (para tools/reports_dashboard.py). La CLAVE es un secreto del Worker.

const KINDS = new Set([undefined, "federated_eval", "gps_eval"]);   // undefined = informe de calidad
const MAX_BYTES = 20000;

function clean(v, depth = 0) {
  // solo números, booleanos, null, textos cortos, listas y objetos poco profundos
  if (depth > 5) return false;
  if (v === null || typeof v === "number" || typeof v === "boolean") return true;
  if (typeof v === "string") return v.length <= 200;    // p. ej. el veredicto de calidad
  if (Array.isArray(v)) return v.length <= 50 && v.every((x) => clean(x, depth + 1));
  if (typeof v === "object") return Object.keys(v).length <= 60 && Object.entries(v).every(([k, x]) => k.length <= 60 && clean(x, depth + 1));
  return false;
}

export default {
  async fetch(req, env) {
    const url = new URL(req.url);
    if (req.method === "GET" && url.pathname === "/export") {
      if (!env.EXPORT_KEY || url.searchParams.get("key") !== env.EXPORT_KEY) return new Response("no", { status: 403 });
      const out = [];
      let cursor;
      do {
        const page = await env.REPORTS.list({ cursor });
        for (const k of page.keys) out.push(JSON.parse(await env.REPORTS.get(k.name)));
        cursor = page.list_complete ? undefined : page.cursor;
      } while (cursor);
      return Response.json(out);
    }
    if (req.method !== "POST") return new Response("Pizarra · informes anónimos", { status: 200 });
    const txt = await req.text();
    if (txt.length > MAX_BYTES) return new Response("demasiado grande", { status: 413 });
    let r;
    try { r = JSON.parse(txt); } catch { return new Response("JSON no válido", { status: 400 }); }
    if (typeof r !== "object" || !r || !r.report_version || !/^[0-9a-f]{12}$/.test(r.report_id || "") || !KINDS.has(r.kind) || !clean(r))
      return new Response("informe no válido", { status: 400 });
    r.received = new Date().toISOString().slice(0, 7);            // solo año y mes
    await env.REPORTS.put(`${r.received}_${r.report_id}`, JSON.stringify(r));
    return Response.json({ ok: true });
  },
};
