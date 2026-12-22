const {test} = require("node:test"), assert = require("node:assert/strict"), E = require("../web/assets/espacio.js");
const D = {L: 105, W: 68}, fila = (team, x, v = {}) => [10, 25, 43, 58].map((y) => ({team, x, y, ...v}));
test("Equipos simétricos se reparten el campo a medias", () => {
  const r = E.calcular([...fila("A", 30), ...fila("B", 75)], D);
  assert.ok(Math.abs(r.A - 50) < 0.5 && Math.abs(r.A + r.B - 100) < 1e-9); assert.equal(r.visto, 1);
});
test("El punto es de quien está más cerca, y en medio es de nadie", () => {
  const r = E.calcular([...fila("A", 30), ...fila("B", 75)], D), en = (x, y) => r.p[Math.floor(y / 68 * r.ny) * r.nx + Math.floor(x / 105 * r.nx)];
  assert.ok(en(20, 34) > 0.99 && en(90, 34) < 0.01); assert.ok(Math.abs(E.prob(3, 3) - 0.5) < 1e-9);
});
test("Correr hacia delante da más espacio delante", () => {
  const quieto = E.calcular([...fila("A", 30), ...fila("B", 75)], D), corre = E.calcular([...fila("A", 30, {vx: 6}), ...fila("B", 75)], D);
  assert.ok(corre.A > quieto.A + 1);
});
test("Con pocos jugadores no da cifra, y lo que no se ve no cuenta", () => {
  assert.equal(E.calcular([...fila("A", 30), ...fila("B", 75).slice(1)], D), null);
  const r = E.calcular([...fila("A", 30), ...fila("B", 75)], {...D, visto: (x) => x < 50});
  assert.ok(r.A > 95 && r.visto > 0.4 && r.visto < 0.55); assert.ok(Number.isNaN(r.p[r.nx - 1]));
  assert.equal(E.calcular([...fila("A", 30), ...fila("B", 75)], {...D, visto: () => false}), null);
});
test("Sabe qué trozo de campo enseña la cámara", () => {
  // imagen de 1000×500 que ve x de 20 a 70 e y de 10 a 35 (sin perspectiva)
  const H = [0.05, 0, 20, 0, 0.05, 10, 0, 0, 1], Hpi = [20, 0, -400, 0, 20, -200, 0, 0, 1], ve = E.enPlano(H, Hpi, 1000, 500);
  assert.ok(ve(45, 20) && !ve(10, 20) && !ve(45, 40) && !ve(80, 20));
  const neg = E.enPlano(H, Hpi.map((v) => -v), 1000, 500); assert.ok(neg(45, 20) && !neg(10, 20));   // el signo de H es arbitrario
});
test("La media usa solo lo medido y calla si casi nunca se puede calcular", () => {
  const fps = 10, N = 600, I = [1, 0, 0, 0, 1, 0, 0, 0, 1], pista = (team, x, y) => ({team, f0: 0, x: Array(N).fill(x), y: Array(N).fill(y), v: Array(N).fill(0), est: []});
  const d = (homs) => ({meta: {fps, width: 105, height: 68}, homs: {step: 1, H: homs}, tracks: [10, 25, 43, 58].flatMap((y) => [pista("A", 30, y), pista("B", 75, y)])});
  const op = {...D, inv: (H) => H}, llena = E.media(d(Array(N).fill(I)), 0, N - 1, op);
  assert.ok(Math.abs(llena.A - 50) < 1 && llena.parte === 1);
  assert.equal(E.media(d(Array(N).fill(null).map((_, i) => (i < 30 ? I : null))), 0, N - 1, op), null);       // 5 % del tiempo
  const est = d(Array(N).fill(I)); est.tracks.forEach((t) => (t.est = [[0, N - 1]])); assert.equal(E.media(est, 0, N - 1, op), null);
});
const I = [1, 0, 0, 0, 1, 0, 0, 0, 1], N = 1200, FPS = 10, op = {...D, inv: (H) => H};
// x(k): posición de A y de B en el fotograma k
const juego = (xa, xb, w = 105) => ({meta: {fps: FPS, width: w, height: 68}, homs: {step: 1, H: Array(N).fill(I)}, tracks: [10, 25, 43, 58].flatMap((y) => [["A", xa], ["B", xb]].map(([team, x]) =>
  ({team, f0: 0, x: Array.from({length: N}, (_, k) => x(k)), y: Array(N).fill(y), v: Array(N).fill(0), est: []})))});
test("El mapa dice quién domina cada zona y deja vacío lo que no se ve", () => {
  const z = E.media(juego(() => 30, () => 75), 0, N - 1, op).zonas;
  assert.equal(z.length, 18); assert.ok(z[0].A > 95 && z[5].A < 5 && z[12].A > 95);
  const v = E.media(juego(() => 30, () => 75, 50), 0, N - 1, op).zonas;       // la cámara solo enseña x < 50
  assert.ok(v[0] && v[1] && !v[3] && !v[5]);
});
test("Tras el descanso se gira: no mezcla las dos porterías", () => {
  const d = juego((k) => (k < 600 ? 30 : 75), (k) => (k < 600 ? 75 : 30));
  const sin = E.media(d, 0, N - 1, op).zonas, con = E.media(d, 0, N - 1, {...op, descanso: 600}).zonas;
  assert.ok(Math.abs(sin[0].A - 50) < 5 && con[0].A > 95 && con[5].A < 5);
  assert.ok(E.media(d, 600, N - 1, {...op, descanso: 600}).zonas[0].A < 5);      // solo la segunda parte: como se ve
});
test("Los momentos de una zona son del equipo que la domina y están separados", () => {
  const z = E.media(juego(() => 30, () => 75), 0, N - 1, op).zonas[0];
  assert.ok(z.masA.length >= 2 && z.masA.length <= 5 && !z.masB.length);
  z.masA.slice(1).forEach((f, i) => assert.ok(f - z.masA[i] >= 200));
});
