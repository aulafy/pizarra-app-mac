const {test} = require("node:test"), assert = require("node:assert/strict"), fs = require("node:fs"), path = require("node:path");
const src = fs.readFileSync(path.join(__dirname, "..", "web", "assets", "library.js"), "utf8");
const ordenar = new Function(src.match(/function ordenar[\s\S]*?\n}/)[0] + "; return ordenar;")();
const orden = (...n) => ordenar(n.map((name) => ({ name }))).map((f) => f.name);
test("Los vídeos de un partido se ordenan como se grabaron", () => {
  assert.deepEqual(orden("parte 10.mp4", "parte 2.mp4", "parte 1.mp4"), ["parte 1.mp4", "parte 2.mp4", "parte 10.mp4"]);
  assert.deepEqual(orden("GX010013.MP4", "GX020012.MP4", "GX010012.MP4", "GX020013.MP4"), ["GX010012.MP4", "GX020012.MP4", "GX010013.MP4", "GX020013.MP4"]);
});
