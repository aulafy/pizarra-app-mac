#!/usr/bin/env node
"use strict";
/* Textos en español de la interfaz que se quedarían sin traducir con el idioma en inglés.
 * Saca los del HTML (nodos, title, placeholder, aria-label) y las cadenas del JavaScript partidas por etiquetas, como las
 * verá el navegador, y las pasa por el traductor de verdad (web/assets/i18n.js). Los huecos ${…} se prueban con un nombre y
 * con un número. Uso: node tools/i18n_extract.cjs [página o archivo…]   →  lista en JSON. Lo usa tests/i18n.test.cjs. */
const fs = require("node:fs"), path = require("node:path"), vm = require("node:vm");
const WEB = path.join(__dirname, "..", "web"), lee = (f) => fs.readFileSync(path.join(WEB, f), "utf8");
// páginas del producto. Las de trabajo interno (anotador, etiquetar, revisar) están solo en español
const ARCHIVOS = ["index.html", "en-directo.html", "partido.html", "informe.html", "calibrar.html", "equipos.html", "evolucion.html",
  "primera-persona.html", "previa.html", ...["common", "notas", "library", "partido", "informe", "calibrar", "equipos", "evolucion", "coach",
    "cobertura", "revision-pases", "continuidad", "resumen", "primera-persona", "previa"].map((x) => `assets/${x}.js`), "servidor"]
  .filter((f) => f === "servidor" || fs.existsSync(path.join(WEB, f)));   // la edición pública no lleva todas las páginas

function traductor() {
  const doc = { documentElement: {}, readyState: "loading", addEventListener() {}, querySelector: () => null, getElementById: () => null, title: "" };
  const ctx = vm.createContext({ document: doc, navigator: { language: "en" }, localStorage: { getItem: () => "en" }, setInterval() {}, MutationObserver: class { observe() {} }, console, URLSearchParams });
  ctx.window = ctx;
  for (const f of ["i18n-en.js", "i18n-en-extra.js", "i18n.js"]) vm.runInContext(lee(`assets/${f}`), ctx);
  return ctx.t;
}
// español: alguna palabra o letra que no existe en inglés. Lo demás (m/min, PDF, nombres de ligas) no necesita traducción
const ES = /[áéíóúñ¿¡«]|(^|[^\p{L}])(el|la|los|las|un|una|del|de|con|para|por|sin|que|se|su|es|son|al|en|y|o|si|este|esta|estos|solo|todo|todos|todas|cada|partido|partidos|equipo|equipos|jugador|jugadores|campo|pase|pases|tiro|tiros|puesto|banda|datos|rival|jugada|jugadas|cargando|guardar|guardado|borrar|cancelar|cancelado|siguiente|anterior|pendiente|abrir|cerrar|volver|informe|portero|contra|presion|bloque|bloques|entradas|carreras|duelos|lado|alto|bajo|medio|hueco|marcador|resultado|fecha|nombre|dorsal|dorsales|tramo|tramos|minuto|hora|punto|puntos|línea|esquina|penalti|calibración|análisis|vídeo|modelo|modelos|vacío|falta|faltan|horario|plantilla|editar|exportar|imprimir|generar|descargar|listo|probable|sprints medidos|contexto|visitante|fuera|dentro|no hay|nada)(?=$|[^\p{L}])/iu;
// códigos, rutas y siglas que no son texto, y palabras que se escriben igual en los dos idiomas
const NEUTRO = /^(WWDLW|LDWWW|en-GB|es-ES|[\w{}\u0001\u0002/.-]+\.(csv|pdf|json|mp4)|data\/.*)$/;
// mensajes que llegan del servidor y de los pasos del análisis, y nombres de los puntos del campo
const PYTHON = ["serve.py", "analyze.py", "analytics/metrics.py", "analytics/biblioteca.py", "analytics/paquete.py"];
function dePython() {
  const out = Object.values(JSON.parse(lee("assets/landmarks.json")).points).map((p) => p.name);
  for (const f of PYTHON) {
    const src = fs.readFileSync(path.join(WEB, "..", f), "utf8").replace(/"\s*\n\s*f?"/g, "");      // cadenas partidas en varias líneas
    for (const m of src.matchAll(/(?:\bstep\(|step=|_err\(\d+, |(?:RuntimeError|ValueError|NoValido|FileExistsError|CalibrationNeeded|CalibrationNeededError)\(|(?:_cancelado|_fallid[oa])\(mid, |\w+_error=)f?"([^"]+)"/g))
      out.push(m[1].replace(/\{[^}]*\}/g, () => "\u00010\u0002"));
  }
  // puntos y líneas del campo de calibrar.html: salen de aquí con las medidas de cada partido
  const campo = fs.readFileSync(path.join(WEB, "..", "analytics/profile.py"), "utf8");
  for (const m of campo.slice(campo.indexOf("def landmarks(")).matchAll(/"([A-ZÁÉÍÓÚ][^"\n]{4,60})"/g)) out.push(m[1]);
  return out;
}
// nombres de elementos, selectores y claves: nunca se ven
const IDENT = /^[#.]?[a-z][\w.-]*(\[[^\]]*\])?$|^pizarra\.[\w.]+$|^(Arrow\w+|\\ufeff|input, .*|[#.][\w-]+ [.\w-]+|[a-z]+(-[a-z]+)+( \S+)?|small muted|AbortError|button, input, select, textarea, a\[href\], summary|WWDLW|LDWWW|\w[\w-]*\.html\S*)$/;
const CODIGO = /[{}=]|;\S|;$|=>|\(\)|\.js\b|\.json\b|^[#.][\w-]+$|px\b|rgba?\(|^\w+:\w+$|^\/|:not\(|\[data-/;
// con el diccionario inglés de macOS: una palabra que no es inglesa y sale igual que entró está sin traducir
const INGLES = fs.existsSync("/usr/share/dict/words") ? new Set(fs.readFileSync("/usr/share/dict/words", "utf8").toLowerCase().split("\n")) : null;
// nombres propios, unidades y palabras de informática que no están en ese diccionario
const VALE = new Set(`pizarra ríos qwen breeze espn gpx tcx csv json pdf mp4 api veo elo poisson modelos setup gps xml metrica sportscode kloppy aulafy github chrome safari edge brave
  premier league matchday wembley min seg beta sprints sprint km kmh online web app ios mac macs alt id ids docs github.com mundo deportivo guardian bbc alevín blob https http learntouseai gmail veo reeplayer fifa fps jack javi
  context setup.md readme data_contribution nacsport longomatch codeball socceraction hudl martj42 international_results openfootball calib garcía vs dfl bundesliga england won dataset dist`.split(/\s+/));
function sueltas(antes, despues) {
  if (!INGLES) return [];
  const pal = (x) => x.replace(/\S*[_/]\S*|\S+\.md|\.venv\S*/g, " ").toLowerCase().match(/\p{L}{4,}/gu) || [], tras = new Set(pal(despues));
  return pal(antes).filter((w) => tras.has(w) && !VALE.has(w) && !INGLES.has(w) && !INGLES.has(w.replace(/s$/, "")) && !INGLES.has(w.replace(/(ed|es|ing)$/, "")));
}
const limpia = (s) => s.replace(/&nbsp;/g, " ").replace(/&amp;/g, "&").replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/\\n/g, " ").replace(/\\(["'`])/g, "$1").replace(/\s+/g, " ").trim();

function deHtml(h) {
  const out = []; h = h.replace(/<(script|style)[\s\S]*?<\/\1>/g, " ").replace(/<!--[\s\S]*?-->/g, " ");
  for (const m of h.matchAll(/(?:title|placeholder|aria-label|data-tip)="([^"]+)"/g)) out.push(m[1]);
  return out.concat(h.split(/<[^>]*>/));
}
// cadenas de un JS, también las de dentro de los huecos ${…} de las plantillas, sin comentarios ni expresiones regulares
function deJs(src) {
  const out = [];
  const lee = (i, fin) => {
    while (i < src.length && src[i] !== fin) {
      const c = src[i];
      if (src.startsWith("//", i)) { i = src.indexOf("\n", i); if (i < 0) return src.length; }
      else if (src.startsWith("/*", i)) i = src.indexOf("*/", i) + 2;
      else if (c === "/" && /(^|[=(,:!&|?{};\n[]|return)\s*$/.test(src.slice(Math.max(0, i - 12), i))) {
        for (i++; src[i] !== "/" && src[i] !== "\n"; i++) { if (src[i] === "\\") i++; else if (src[i] === "[") while (src[i] !== "]") i += src[i] === "\\" ? 2 : 1; }
        i++;
      }
      else if (c === '"' || c === "'") { let s = ""; for (i++; src[i] !== c && src[i] !== "\n"; i++) { if (src[i] === "\\") s += src[i++]; s += src[i]; } i++; out.push(s); }
      else if (c === "`") {
        let s = "", k = 0;
        for (i++; src[i] !== "`";) {
          if (src[i] === "\\") { s += src[i] + src[i + 1]; i += 2; }
          else if (src.startsWith("${", i)) { i = lee(i + 2, "}") + 1; s += `\u0001${k++}\u0002`; }
          else s += src[i++];
        }
        i++; out.push(s);
      }
      else if (c === "{") i = lee(i + 1, "}") + 1;
      else i++;
    }
    return i;
  };
  lee(0, "\0");
  return out;
}

function pendientes(archivos = ARCHIVOS) {
  const t = traductor(), res = new Map();
  for (const f of archivos) {
    const src = f === "servidor" ? "" : lee(f), brutos = f === "servidor" ? dePython() : f.endsWith(".html")
      ? deHtml(src).map((x) => `<b>${x}`).concat(...[...src.matchAll(/<script>([\s\S]*?)<\/script>/g)].map((m) => deJs(m[1]))) : deJs(src);
    for (const bruto of brutos) {
      // lo que va entre etiquetas se ve siempre, aunque sea una palabra suelta en minúsculas («atajos»); en el JavaScript puede ser una clave
      const visible = /<\/?[a-z]/.test(bruto);
      const atr = [...bruto.matchAll(/(?:title|placeholder|aria-label|data-tip)="([^"]+)"/g)].map((m) => m[1]);
      for (const x of [...atr, ...bruto.split(/<[^>]*(?:>|$)|^[^<>]*">/)]) {
        const s = limpia(x);
        const fijo = s.replace(/\u0001\d+\u0002/g, " ");
        if (!s || NEUTRO.test(s) || !visible && IDENT.test(s) && !/[áéíóúñ]/.test(s) || CODIGO.test(fijo) || !visible && /^[\w-]+$/.test(s) && s === s.toLowerCase() && !/[áéíóúñ]/.test(s) || !/\p{L}{3}/u.test(fijo)) continue;
        const llena = (v) => s.replace(/\u0001\d+\u0002/g, v).replace(/^[7 ]+(?=\p{Lu})/u, "");
        const bien = (a) => { const b = t(a); return !sueltas(a, b).length && !(ES.test(fijo) && (b === a || ES.test(b.replace(/Ríos|Mundo Deportivo|«|»|CONTEXTO_PARTIDO|\bEN\b|\bY\b/g, "")))); };
        if (["Ríos", "7", ""].some((v) => bien(llena(v)))) continue;
        res.set(s.replace(/\u0001(\d+)\u0002/g, "{$1}"), f);
      }
    }
  }
  return res;
}
module.exports = { pendientes, traductor, ARCHIVOS };
if (require.main === module) {
  const r = pendientes(process.argv.length > 2 ? process.argv.slice(2) : undefined);
  let f = ""; for (const [s, a] of r) { if (a !== f) console.log(`\n## ${f = a}`); console.log(JSON.stringify(s)); }
  console.error(`${r.size} sin traducir`);
}
