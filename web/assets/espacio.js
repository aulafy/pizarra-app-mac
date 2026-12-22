/* Control del espacio: qué equipo llegaría antes a cada punto del campo que ve la cámara.
 * Tiempo de llegada como en Spearman (2017) simplificado: 0,7 s siguiendo como va y luego a 5 m/s en línea recta.
 * La diferencia entre el más rápido de cada equipo pasa a probabilidad con una curva logística (σ = 0,45 s).
 * Fuera de plano no se calcula: allí puede haber jugadores que no se ven. */
const Espacio = (() => {
  const REACCION = 0.7, VEL = 5, SIGMA = 0.45, MIN_JUG = 4;
  const llegada = (j, x, y) => REACCION + Math.hypot(x - j.x - (j.vx || 0) * REACCION, y - j.y - (j.vy || 0) * REACCION) / VEL;
  const prob = (ta, tb) => 1 / (1 + Math.exp((-Math.PI / Math.sqrt(3) / SIGMA) * (tb - ta)));   // de que llegue antes A
  /** jug: [{team:"A"|"B", x, y, vx, vy}] en metros; visto(x, y): ¿lo enseña la cámara?
   * Devuelve null si no hay bastantes jugadores; si no, la rejilla con la probabilidad de A (NaN = no se ve) y el reparto. */
  function calcular(jug, { L, W, visto = () => true, celda = 2 }) {
    const A = jug.filter((j) => j.team === "A"), B = jug.filter((j) => j.team === "B");
    if (A.length < MIN_JUG || B.length < MIN_JUG) return null;
    const nx = Math.round(L / celda), ny = Math.round(W / celda), p = new Float32Array(nx * ny).fill(NaN);
    let n = 0, a = 0;
    for (let r = 0; r < ny; r++) for (let c = 0; c < nx; c++) {
      const x = ((c + 0.5) * L) / nx, y = ((r + 0.5) * W) / ny;
      if (!visto(x, y)) continue;
      let ta = Infinity, tb = Infinity;
      for (const j of A) ta = Math.min(ta, llegada(j, x, y));
      for (const j of B) tb = Math.min(tb, llegada(j, x, y));
      n++; a += p[r * nx + c] = prob(ta, tb);
    }
    return n ? { p, nx, ny, A: (100 * a) / n, B: 100 - (100 * a) / n, visto: n / (nx * ny) } : null;
  }
  /** ¿Cae el punto del campo dentro de la imagen y delante de la cámara? H: píxeles -> campo; Hpi: su inversa (9 números). */
  function enPlano(H, Hpi, w, h) {
    const q = [w / 2, h * 0.75], k0 = H[6] * q[0] + H[7] * q[1] + H[8];
    const cx = (H[0] * q[0] + H[1] * q[1] + H[2]) / k0, cy = (H[3] * q[0] + H[4] * q[1] + H[5]) / k0;
    const signo = Math.sign(Hpi[6] * cx + Hpi[7] * cy + Hpi[8]);
    return (x, y) => {
      const k = Hpi[6] * x + Hpi[7] * y + Hpi[8];
      if (Math.sign(k) !== signo) return false;
      const u = (Hpi[0] * x + Hpi[1] * y + Hpi[2]) / k, v = (Hpi[3] * x + Hpi[4] * y + Hpi[5]) / k;
      return u >= 0 && u <= w && v >= 0 && v <= h;
    };
  }
  const MUESTRAS = 300, MEDIA_MIN = 0.1;
  // 18 zonas: 6 a lo largo × 3 a lo ancho (carriles). Una zona cuenta en un instante si se ve al menos la mitad de ella.
  const ZX = 6, ZY = 3, ZONA_VISTA = 0.5, ZONA_N = 10, ZONA_PARTE = 0.1, CLAROS = 5, SEPARA_S = 20;
  /** Probabilidad media de A en cada zona de una rejilla de calcular(); null donde no se ve bastante. */
  function porZonas({ p, nx, ny }, girado = false) {
    const s = new Float64Array(ZX * ZY), n = new Uint16Array(ZX * ZY), hay = new Uint16Array(ZX * ZY);
    for (let r = 0; r < ny; r++) for (let c = 0; c < nx; c++) {
      let z = Math.floor(((r + 0.5) * ZY) / ny) * ZX + Math.floor(((c + 0.5) * ZX) / nx);
      if (girado) z = ZX * ZY - 1 - z;                     // tras el descanso, medio giro: cada equipo sigue en su portería
      hay[z]++;
      const q = p[r * nx + c];
      if (!Number.isNaN(q)) { n[z]++; s[z] += q; }
    }
    return Array.from(s, (v, z) => (n[z] >= ZONA_VISTA * hay[z] && n[z] ? v / n[z] : null));
  }
  /** Los instantes en que un equipo dominó más una zona, separados entre sí. */
  function claros(ms, signo, separa) {
    const out = [];
    for (const m of ms.filter((x) => signo * (x.q - 0.5) > 0.1).sort((x, y) => signo * (y.q - x.q))) {
      if (out.length >= CLAROS) break;
      if (out.every((o) => Math.abs(o.f - m.f) >= separa)) out.push(m);
    }
    return out.map((m) => m.f).sort((x, y) => x - y);
  }
  /** Resumen por zona: A = % medio, parte = en qué parte de los instantes mirados hay dato, y los más claros de cada equipo. */
  function resumirZonas(ms, mirados, fps) {
    return ms.map((m) => (m.length >= ZONA_N && m.length / mirados >= ZONA_PARTE
      ? { A: (100 * m.reduce((s, x) => s + x.q, 0)) / m.length, parte: m.length / mirados, masA: claros(m, 1, SEPARA_S * fps), masB: claros(m, -1, SEPARA_S * fps) } : null));
  }
  /** Reparto medio entre dos fotogramas, con posiciones medidas (no estimadas). inv: inversa de una homografía.
   * Null si se puede calcular en menos del 10 % de los momentos mirados. descanso: fotograma del cambio de campo; si el
   * tramo lo cruza, las zonas de después se giran para quedar como al principio del tramo. */
  function media(d, fa, fb, { L, W, inv, descanso = null }) {
    const fps = d.meta.fps, paso = Math.max(Math.round(fps), Math.ceil((fb - fa + 1) / MUESTRAS)), dt = Math.round(fps * 0.2);
    const pos = (t, k) => (k >= 0 && k < t.x.length && t.x[k] != null && !(t.est || []).some(([a, b]) => k >= a && k <= b) ? [t.x[k], t.y[k]] : null);
    let n = 0, mirados = 0, a = 0;
    const zonas = Array.from({ length: ZX * ZY }, () => []), segunda = (f) => descanso != null && f >= descanso;
    for (let f = Math.ceil(fa); f <= fb; f += paso) {
      mirados++;
      const H = d.homs?.H[Math.round(f / d.homs.step)], Hpi = H && inv(H);
      if (!Hpi) continue;
      const jug = [];
      for (const t of d.tracks) {
        if (t.team !== "A" && t.team !== "B") continue;
        const k = f - t.f0, p = pos(t, k);
        if (!p || p[0] < 0 || p[1] < 0 || p[0] > L || p[1] > W) continue;
        const i = t.v?.[k] != null && pos(t, k - dt), g = i && pos(t, k + dt), s = (2 * dt) / fps;
        jug.push({ team: t.team, x: p[0], y: p[1], vx: g ? (g[0] - i[0]) / s : 0, vy: g ? (g[1] - i[1]) / s : 0 });
      }
      const r = calcular(jug, { L, W, celda: 3, visto: enPlano(H, Hpi, d.meta.width, d.meta.height) });
      if (!r) continue;
      n++; a += r.A;
      porZonas(r, segunda(f) !== segunda(fa)).forEach((q, z) => { if (q != null) zonas[z].push({ f, q }); });
    }
    return mirados && n >= 10 && n / mirados >= MEDIA_MIN ? { A: a / n, B: 100 - a / n, parte: n / mirados, zonas: resumirZonas(zonas, mirados, fps) } : null;
  }
  return { media, calcular, enPlano, llegada, prob, porZonas, MIN_JUG, ZX, ZY };
})();
if (typeof module !== "undefined") module.exports = Espacio;
