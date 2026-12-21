const {test} = require("node:test"), assert = require("node:assert/strict"), fs = require("node:fs"), path = require("node:path");
const src = fs.readFileSync(path.join(__dirname, "..", "web", "assets", "common.js"), "utf8");
const trozo = src.slice(src.indexOf("const possessionNote"), src.indexOf("/** Dominio, entradas"))
  + src.slice(src.indexOf("/** Sobre qué parte del tramo salen"), src.indexOf("/** Fila «Espacio»"));
const fmt = (v, d = 0) => (v == null ? "—" : v.toFixed(d).replace(".", ","));
const { formaConBase, shapeNote } = new Function("fmt", trozo + "; return { formaConBase, shapeNote };")(fmt);
test("Con menos del 10 % del tiempo no se da la forma del equipo", () => {
  assert.deepEqual(formaConBase(30, 20, 0.05), { width: null, depth: null });
  assert.deepEqual(formaConBase(30, 20, 0.1), { width: 30, depth: 20 });
});
test("La nota de la forma dice sobre qué parte del tiempo sale cada equipo", () => {
  assert.equal(shapeNote("Rayo", 0.314, "Sur", 0.29),
    "Anchura y profundidad sobre el 31 % del tiempo (Rayo) y el 29 % (Sur). Solo cuentan los jugadores a la vista.");
});
