const {test} = require("node:test"), assert = require("node:assert/strict"), fs = require("node:fs"), path = require("node:path");
const src = fs.readFileSync(path.join(__dirname, "..", "web", "assets", "common.js"), "utf8");
const trozo = src.slice(src.indexOf("/** Color de texto sobre un fondo"), src.indexOf("/** Siglas:"));
const { inkOn, contrast, readable } = new Function(trozo + "; return { inkOn, contrast, readable };")();
test("Con cualquier color de camiseta, las letras se leen", () => {
  for (let r = 0; r < 256; r += 51) for (let g = 0; g < 256; g += 51) for (let b = 0; b < 256; b += 51) {
    const c = "#" + [r, g, b].map((x) => x.toString(16).padStart(2, "0")).join("");
    assert.ok(contrast(c, inkOn(c)) >= 4.4, `letras sobre ${c}`);
    assert.ok(contrast(readable(c, "#ffffff", 4.5), "#ffffff") >= 4.5, `${c} en el informe`);
    assert.ok(contrast(readable(c), "#0a0f0d") >= 3, `${c} en la web`);
  }
});
