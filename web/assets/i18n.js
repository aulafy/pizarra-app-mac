/* Idioma de la interfaz (español / English).
 *
 * La interfaz está escrita en español directamente en el HTML y en el JavaScript. En vez de reescribir cada texto,
 * este archivo traduce lo que se ve: nodos de texto y atributos (title, placeholder, aria-label), también lo que se
 * genera después (observador de cambios), y los mensajes de prompt/confirm/alert. El diccionario va del texto en
 * español al inglés (web/assets/i18n-en.js); los números se tratan como huecos: «El 43 % del vídeo» y «El 30 % del
 * vídeo» usan la misma entrada «El {0} % del vídeo». Lo que no está en el diccionario se queda en español.
 */
(function () {
  const KEY = "pizarra.lang";
  let lang = "es";
  try { lang = localStorage.getItem(KEY) || ((navigator.language || "es").toLowerCase().startsWith("es") ? "es" : "en"); } catch { /* sin almacenamiento */ }
  window.PIZARRA_LANG = lang;
  document.documentElement.lang = lang;

  const NUM = /\d+(?:[.,]\d+)*/g;
  const norm = (s) => s.replace(/\s+/g, " ").trim();
  const template = (s) => { let i = 0; return s.replace(NUM, () => `{${i++}}`); };

  // diccionario: exacto y por plantilla (números como huecos)
  let exact = null, byTemplate = null;
  function load() {
    if (exact) return;
    exact = new Map(); byTemplate = new Map();
    for (const [es, en] of Object.entries(window.PIZARRA_EN || {})) {
      const k = norm(es);
      exact.set(k, en);
      if (/\{\d+\}/.test(k)) byTemplate.set(k, en);           // ya es plantilla
      else if (/\d/.test(k)) byTemplate.set(template(k), en);
    }
  }

  function t(s) {
    if (lang === "es" || s == null) return s;
    load();
    const raw = String(s), k = norm(raw);
    if (!k) return raw;
    let out = exact.get(k);
    if (out == null) {
      const nums = k.match(NUM) || [];
      const tpl = byTemplate.get(template(k));
      if (tpl != null) out = tpl.replace(/\{(\d+)\}/g, (_, i) => nums[+i] ?? "");
    }
    if (out == null) {                                       // frases con nombres dentro: reglas con expresiones
      let r = k;
      for (const [re, rep] of window.PIZARRA_EN_RE || []) r = r.replace(re, rep);
      if (r !== k) out = r;
    }
    if (out == null && !t._inner) {                          // varias frases o piezas « · » en un mismo texto
      const parts = k.split(/(?<=[.;])\s+|(?=\s·\s)|(?<=\s·)\s/);
      if (parts.length > 1) {
        t._inner = true;
        const tr = parts.map((x) => t(x));
        t._inner = false;
        if (tr.some((x, i) => x !== parts[i])) out = tr.join(" ").replace(/\s+·\s+/g, " · ").replace(/\s{2,}/g, " ");
      }
    }
    if (out == null) return raw;
    // conservar los espacios de alrededor (los nodos de texto los usan para separar)
    const lead = raw.match(/^\s*/)[0], trail = raw.match(/\s*$/)[0];
    return lead + out + trail;
  }
  window.t = t;

  const ATTRS = ["title", "placeholder", "aria-label", "data-tip"];
  const SKIP = new Set(["SCRIPT", "STYLE", "TEXTAREA", "CODE", "PRE"]);
  const done = new WeakMap();                               // nodo → texto ya traducido (no repetir)

  function translateNode(n) {
    if (n.nodeType === 3) {
      const p = n.parentNode;
      if (!p || SKIP.has(p.nodeName) || p.closest?.("[data-no-i18n]")) return;
      if (done.get(n) === n.nodeValue) return;
      const v = t(n.nodeValue);
      if (v !== n.nodeValue) n.nodeValue = v;
      done.set(n, n.nodeValue);
      return;
    }
    if (n.nodeType !== 1 || SKIP.has(n.nodeName) || n.hasAttribute?.("data-no-i18n")) return;
    for (const a of ATTRS) {
      const v = n.getAttribute?.(a);
      if (v) { const tv = t(v); if (tv !== v) n.setAttribute(a, tv); }
    }
    if ((n.nodeName === "INPUT" || n.nodeName === "BUTTON") && (n.type === "submit" || n.type === "button") && n.value) {
      const tv = t(n.value); if (tv !== n.value) n.value = tv;
    }
    for (const c of n.childNodes) translateNode(c);
  }

  function translateAll() { translateNode(document.body); document.title = t(document.title); }

  if (lang !== "es") {
    // mensajes del navegador
    const P = window.prompt, C = window.confirm, A = window.alert;
    window.prompt = (m, d) => P.call(window, t(m), d);
    window.confirm = (m) => C.call(window, t(m));
    window.alert = (m) => A.call(window, t(m));
    const obs = new MutationObserver((ms) => {
      for (const m of ms) {
        if (m.type === "characterData") translateNode(m.target);
        else if (m.type === "attributes") translateNode(m.target);
        else m.addedNodes.forEach(translateNode);
      }
    });
    const start = () => {
      translateAll();
      obs.observe(document.body, { childList: true, subtree: true, characterData: true, attributes: true, attributeFilter: ATTRS });
    };
    if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start); else start();
  }

  // selector de idioma: botón «ES · EN» en la cabecera (en cualquier elemento con data-lang-switch, o en la barra)
  function addSwitch() {
    const host = document.querySelector("[data-lang-switch]") || document.querySelector(".topbar, header");
    if (!host || document.getElementById("langSwitch")) return;
    const b = document.createElement("button");
    b.id = "langSwitch"; b.type = "button"; b.className = "btn ghost sm lang-switch"; b.setAttribute("data-no-i18n", "");
    b.title = lang === "es" ? "Change language to English" : "Cambiar el idioma a español";
    b.innerHTML = lang === "es" ? "<b>ES</b> · EN" : "ES · <b>EN</b>";
    b.onclick = () => { try { localStorage.setItem(KEY, lang === "es" ? "en" : "es"); } catch { /* */ } location.reload(); };
    host.appendChild(b);
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", addSwitch); else addSwitch();
  setInterval(addSwitch, 1500);                             // por si un script rehace la cabecera
})();
