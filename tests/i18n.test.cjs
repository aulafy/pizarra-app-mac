// Con el idioma en inglés no puede quedar ningún texto en español en las páginas del producto.
const {test} = require("node:test"), assert = require("node:assert/strict");
const {pendientes, traductor} = require("../tools/i18n_extract.cjs");
test("Todos los textos tienen traducción", () => assert.deepEqual([...pendientes()].map(([s, f]) => `${f}: ${s}`), []));
test("Los huecos admiten nombres y motivos, y los números se conservan", () => {
  const t = traductor();
  assert.equal(t("No se pudo guardar: disco lleno"), "Couldn't save: disco lleno");
  assert.equal(t("¿Borrar el partido «Rayo – Getafe (B)»? Se eliminan el vídeo y todos sus datos. No se puede deshacer. La ficha sigue hasta 14 días en las copias de seguridad de este Mac.").slice(0, 38), "Delete the match “Rayo – Getafe (B)”? ");
  assert.equal(t(" 11 confirmadas · 3 pendientes. "), " 11 confirmed · 3 pending. ");
  assert.equal(t("Ana García"), "Ana García");
});
test("El detector ve lo que falta", () => {
  const fs = require("node:fs"), path = require("node:path"), f = path.join(__dirname, "..", "web", "assets", ".prueba-i18n.js");
  fs.writeFileSync(f, 'const a = cond ? "Frase nueva del equipo" : `Otra ${x.y("b")} para el ${z} balón`; // comentario del partido\n');
  try { assert.equal(pendientes(["assets/.prueba-i18n.js"]).size, 2); } finally { fs.unlinkSync(f); }
});
test("El texto escrito en el CSS tiene su versión en inglés", () => {
  const fs = require("node:fs"), path = require("node:path"), dir = path.join(__dirname, "..", "web", "assets");
  for (const f of fs.readdirSync(dir).filter((x) => x.endsWith(".css"))) {
    const lineas = fs.readFileSync(path.join(dir, f), "utf8").split("\n");
    for (const l of lineas) {
      const m = l.match(/^(?!html\[lang)([^{]+?)\s*\{[^}]*content:\s*"[^"]*\p{L}{3}/u);
      if (m) assert.ok(lineas.some((x) => x.startsWith(`html[lang="en"] ${m[1]} {`)), `${f}: ${l.slice(0, 80)}`);
    }
  }
});
