const {test} = require("node:test"), assert = require("node:assert/strict"), fs = require("node:fs"), path = require("node:path");
const src = fs.readFileSync(path.join(__dirname, "..", "web", "assets", "library.js"), "utf8");
const i = src.indexOf("function temporada"), hacer = (hoy) => new Function(src.slice(i, src.indexOf("function pintarAntiguos")).replace(/const hoyISO = .*\n/, `const hoyISO = () => "${hoy}";\n`) + "; return esAntiguo;")();
test("Solo avisa de partidos de temporadas ya terminadas", () => {
  const dic = hacer("2026-12-16"), jun = hacer("2026-06-30"), jul = hacer("2026-07-01");
  assert.equal(dic({ date: "2026-09-01" }), false); assert.equal(dic({ date: "2026-06-30" }), true);
  assert.equal(jun({ date: "2025-08-20" }), false); assert.equal(jul({ date: "2025-08-20" }), true);
  assert.equal(dic({ created: "2025-10-02T10:00:00" }), true); assert.equal(dic({}), false); assert.equal(dic({ date: "mal" }), false);
  assert.equal(dic({ date: "2020-01-01", demo: true }), false); assert.equal(dic({ date: "2027-01-10" }), false);
});
