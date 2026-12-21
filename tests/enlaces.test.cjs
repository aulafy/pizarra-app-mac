const { test } = require("node:test"), assert = require("node:assert/strict"), fs = require("node:fs"), path = require("node:path");
const WEB = path.join(__dirname, "..", "web");
test("Every local page, script and style the app links to is in the package", () => {
  const missing = [], hidden = new Set(["library.js: en-directo.html", "index.html: revisar.html"]);   // solo en la edición completa: library.js no enseña «en directo» y index.html cambia el pie en la pública
  for (const dir of ["", "assets"]) for (const f of fs.readdirSync(path.join(WEB, dir)).filter((x) => /\.(html|js|css)$/.test(x))) {
    // elements hidden in this edition may point to pages that are not included
    const src = fs.readFileSync(path.join(WEB, dir, f), "utf8").replace(/<a [^>]*data-full-only[^>]*>/g, "");
    for (const m of src.matchAll(/(?:href|src)="([\w./-]+\.(?:html|js|css|pdf|svg|png|json))(?:[?#][^"]*)?"/g))
      if (!fs.existsSync(path.join(WEB, m[1]))) missing.push(`${f}: ${m[1]}`);
  }
  assert.deepEqual([...new Set(missing)].filter((x) => !hidden.has(x)), []);
});
