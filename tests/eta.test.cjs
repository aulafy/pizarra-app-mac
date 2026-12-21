const {test} = require("node:test"), assert = require("node:assert/strict"), fs = require("node:fs"), path = require("node:path");
const src = fs.readFileSync(path.join(__dirname, "..", "web", "assets", "common.js"), "utf8");
const etaText = new Function(src.match(/function etaText[\s\S]*?\n}/)[0] + "; return etaText;")();
test("El tiempo que queda se dice redondeado y sin falsa precisión", () => {
  for (const [s, v] of [[null, ""], [NaN, ""], [30, "queda menos de 1 min"], [70, "queda 1 min"], [200, "quedan unos 3 min"], [1500, "quedan unos 25 min"],
    [3550, "quedan unas 1 h"], [3600, "quedan unas 1 h"], [5400, "quedan unas 1 h 30 min"], [20000, "quedan unas 5 h 35 min"]]) assert.equal(etaText(s), v);
});
