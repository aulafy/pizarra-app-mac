"""Informe HTML local: vídeo con esqueleto, gráficas por articulación sincronizadas, apoyos y tabla de asimetrías.

EXPERIMENTAL. El HTML no carga nada de internet: todo va dentro (datos en JSON, gráficas dibujadas con <canvas>).
"""
from __future__ import annotations

import html
import json
import math
import subprocess
from pathlib import Path

import cv2
import numpy as np

from .pose2d import ARISTAS

COL_I, COL_D, COL_C = (255, 140, 40), (60, 90, 255), (220, 220, 220)    # BGR: izquierda azul claro, derecha rojo


def video_anotado(frames, P, conf, apoyos, salida: Path, fps: float):
    """Escribe un MP4 H.264 (vía ffmpeg) con el esqueleto suavizado y el pie de apoyo marcado."""
    h, w = frames[0].shape[:2]
    esc = min(1.0, 1280 / w)
    W, H = int(w * esc) // 2 * 2, int(h * esc) // 2 * 2
    redim = (W, H) != (w, h)                                              # pares para H.264: si no, se redimensiona
    proc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                             "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22",
                             "-movflags", "+faststart", str(salida)], stdin=subprocess.PIPE)
    en_apoyo = {l: np.zeros(len(frames), bool) for l in "id"}
    for l in "id":
        for a, b in apoyos[l]:
            en_apoyo[l][a:b] = True
    izq = {5, 7, 9, 11, 13, 15, 20, 22, 24}
    der = {6, 8, 10, 12, 14, 16, 21, 23, 25}
    gr = max(2, int(3 * esc / 0.66))
    try:
        for t, img in enumerate(frames):
            im = cv2.resize(img, (W, H)) if redim else img.copy()
            p = P[t] * esc
            for a, b in ARISTAS:
                if np.isnan(p[[a, b]]).any():
                    continue
                col = COL_I if (a in izq and b in izq) else COL_D if (a in der and b in der) else COL_C
                cv2.line(im, tuple(int(v) for v in p[a]), tuple(int(v) for v in p[b]), col, gr, cv2.LINE_AA)
            for k in range(len(p)):
                if not np.isnan(p[k]).any():
                    cv2.circle(im, tuple(int(v) for v in p[k]), gr + 1, (255, 255, 255), -1, cv2.LINE_AA)
            for l, k in (("i", 24), ("d", 25)):
                if en_apoyo[l][t] and not np.isnan(p[k]).any():
                    cv2.circle(im, tuple(int(v) for v in p[k]), gr * 4, COL_I if l == "i" else COL_D, gr, cv2.LINE_AA)
            cv2.putText(im, f"{t / fps:5.2f} s", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
            proc.stdin.write(im.tobytes())
    except BaseException:
        proc.kill(); proc.wait()                                          # sin ffmpeg colgado si falla a medias
        raise
    proc.stdin.close()
    if proc.wait():
        raise RuntimeError(f"ffmpeg no pudo escribir el vídeo anotado (código {proc.returncode})")


def _limpio(o):
    if isinstance(o, float):
        return None if math.isnan(o) or math.isinf(o) else round(o, 2)
    if isinstance(o, dict):
        return {k: _limpio(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_limpio(v) for v in o]
    if isinstance(o, np.generic):
        return _limpio(o.item())
    return o


def _f(x, u=""):
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.0f}{u}" if abs(x) >= 10 else f"{x:.1f}{u}"


def escribir_html(res: dict, salida: Path, video_rel: str, titulo: str, origen: str, volver: str | None = None):
    datos = {k: res[k] for k in ("fps", "fotogramas", "series", "confianza", "apoyos", "vista")}
    marcas = []
    for g in res.get("gestos", []):
        if g["tipo"] == "golpeo":
            marcas += [[g["t_armado"], "armado"], [g["t_impacto"], "impacto"]]
        else:
            marcas += [[g["t_contacto"], "contacto"]] + ([[g["t_flexion_max"], "flex. máx."]] if g["t_flexion_max"] is not None else [])
    datos["marcas"] = marcas
    datos = _limpio(datos)
    filas = ""
    for f in res["asimetria"]:
        a = f["asimetria"]
        clase = "" if a is None or (isinstance(a, float) and math.isnan(a)) else ("alta" if a > 15 else "media" if a > 8 else "")
        filas += (f"<tr class='{clase}'><td>{html.escape(f['metrica'])}</td><td>{_f(f['izquierda'], f['unidad'])}</td>"
                  f"<td>{_f(f['derecha'], f['unidad'])}</td><td>{_f(a, ' %')}</td><td>{f['n_i']} / {f['n_d']}</td></tr>")
    apoyos = ""
    for l, nombre in (("i", "Izq."), ("d", "Der.")):
        for x in res["por_pie"][l]:
            apoyos += (f"<tr><td>{nombre}</td><td>{x['inicio_s']:.2f}</td><td>{x['contacto_ms']}</td>"
                       f"<td>{_f(x['rodilla_contacto'], '°')}</td><td>{_f(x['rodilla_max'], '°')}</td>"
                       f"<td>{_f(x['valgo_max'], '°')}</td><td>{x['vista']}</td><td>{x['confianza']:.2f}</td></tr>")
    gestos = ""
    lado = {"i": "izq.", "d": "der."}
    for g in res.get("gestos", []):
        if g["tipo"] == "golpeo":
            o = "d" if g["pierna"] == "i" else "i"
            gestos += (f"<tr><td>Golpeo ({lado[g['pierna']]})</td><td>{g['armado_s']:.2f} → {g['impacto_s']:.2f} s</td>"
                       f"<td>Rodilla {lado[g['pierna']]}: {_f(g['rodilla_armado'], '°')} en el armado, {_f(g['rodilla_impacto'], '°')} en el impacto; "
                       f"cadera {_f(g['cadera_armado'], '°')} → {_f(g['cadera_impacto'], '°')}. "
                       f"Pierna de apoyo ({lado[o]}): rodilla {_f(g['rodilla_apoyo_impacto'], '°')}, ángulo frontal {_f(g['valgo_apoyo_impacto'], '°')}. "
                       f"Tronco {_f(g['tronco_impacto'], '°')}. Pie a {g['velocidad_pie_hs']} alturas/s.</td><td>{g['vista']}</td></tr>")
        else:
            gestos += (f"<tr><td>Aterrizaje</td><td>{g['contacto_s']:.2f} → {_f(g['flexion_max_s'], ' s')}</td>"
                       f"<td>Vuelo {g['vuelo_ms']} ms; desfase entre pies {_f(g['diferencia_pies_ms'], ' ms')}; "
                       f"flexión máx. a los {_f(g['tiempo_a_flexion_max_ms'], ' ms')}. Rodilla en contacto I/D {_f(g['rodilla_contacto_i'], '°')} / {_f(g['rodilla_contacto_d'], '°')}, "
                       f"máx. {_f(g['rodilla_max_i'], '°')} / {_f(g['rodilla_max_d'], '°')}. Ángulo frontal en contacto {_f(g['valgo_contacto_i'], '°')} / {_f(g['valgo_contacto_d'], '°')}, "
                       f"en flexión máx. {_f(g['valgo_max_i'], '°')} / {_f(g['valgo_max_d'], '°')}. Tronco {_f(g['tronco_max'], '°')}.</td><td>{g['vista']}</td></tr>")
    avisos = "".join(f"<li>{html.escape(a)}</li>" for a in res["avisos"]) or "<li>Sin avisos de calidad.</li>"
    rv = res["reparto_vista"]
    resumen = (f"<div class='kpi'><b>{_f(res['cadencia_ppm'])}</b><span>pasos/min (cadencia)</span></div>"
               f"<div class='kpi'><b>{len(res['apoyos']['i'])} / {len(res['apoyos']['d'])}</b><span>apoyos izq. / der.</span></div>"
               f"<div class='kpi'><b>{res['altura_px']:.0f} px</b><span>altura del jugador</span></div>"
               f"<div class='kpi'><b>{res['conf_media_piernas']:.2f}</b><span>confianza media piernas</span></div>"
               f"<div class='kpi'><b>{rv['lateral'] * 100:.0f} / {rv['oblicua'] * 100:.0f} / {rv['frontal'] * 100:.0f} %</b>"
               f"<span>vista lateral / oblicua / frontal</span></div>")
    vuelta = f'<a href="{html.escape(volver)}" style="color:inherit">← Volver</a> · ' if volver else ""
    salida.write_text(PLANTILLA.replace("%VOLVER%", vuelta).replace("%TITULO%", html.escape(titulo)).replace("%ORIGEN%", html.escape(origen))
                      .replace("%VIDEO%", html.escape(video_rel)).replace("%RESUMEN%", resumen)
                      .replace("%FILAS%", filas).replace("%APOYOS%", apoyos or "<tr><td colspan=8>Sin apoyos detectados</td></tr>")
                      .replace("%AVISOS%", avisos).replace("%GESTOS%", gestos or "<tr><td colspan=4>No se detectaron golpeos ni aterrizajes en este tramo.</td></tr>").replace("%DATOS%", json.dumps(datos)), encoding="utf-8")


PLANTILLA = r"""<!doctype html>
<html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Movimiento: %TITULO%</title>
<style>
:root{--bg:#f6f7f9;--fg:#1d232b;--mut:#5b6573;--card:#fff;--line:#dfe3e8;--i:#2b8cff;--d:#ff5a3c;--warn:#fff4d6;--warnb:#e6b84a}
@media (prefers-color-scheme:dark){:root{--bg:#14181d;--fg:#e8ebef;--mut:#9aa4b1;--card:#1d232b;--line:#2e3742;--warn:#3a3218;--warnb:#a8842c}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,-apple-system,sans-serif}
main{max-width:1180px;margin:auto;padding:16px}h1{font-size:22px;margin:4px 0}h2{font-size:17px;margin:22px 0 8px}
.mut{color:var(--mut);font-size:13px}.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px}
.aviso{background:var(--warn);border:1px solid var(--warnb);border-radius:10px;padding:10px 14px;margin:12px 0}
.aviso ul{margin:4px 0 0 18px;padding:0}.grid{display:grid;grid-template-columns:minmax(0,1.25fr) minmax(0,1fr);gap:14px}
@media (max-width:860px){.grid{grid-template-columns:1fr}}video{width:100%;border-radius:8px;background:#000}
.kpis{display:flex;flex-wrap:wrap;gap:10px;margin:10px 0}.kpi{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:8px 12px;min-width:130px}
.kpi b{display:block;font-size:19px}.kpi span{font-size:12px;color:var(--mut)}
canvas{width:100%;height:150px;display:block;cursor:crosshair}.graf{margin-bottom:10px}.graf h3{font-size:13px;margin:0 0 2px;font-weight:600}
table{border-collapse:collapse;width:100%;font-size:13px}th,td{padding:6px 8px;border-bottom:1px solid var(--line);text-align:right}
th:first-child,td:first-child{text-align:left}tr.media td{background:rgba(230,184,74,.18)}tr.alta td{background:rgba(255,90,60,.18)}
.ley{font-size:12px;color:var(--mut)}.ley i{display:inline-block;width:18px;height:3px;vertical-align:middle;margin:0 4px 0 10px}
.tabla{overflow-x:auto}td[style],.tabla td:nth-child(3){text-align:left}
</style></head><body><main>
<h1>Análisis de movimiento: %TITULO%</h1>
<div class="mut">%VOLVER%%ORIGEN% · Pizarra · Análisis del movimiento (experimental) · pose 2D RTMPose-m Halpe26</div>
<div class="aviso"><b>Función experimental, en fase inicial de desarrollo.</b> Las cifras se estiman en 2D a partir
de vídeo, son aproximadas y pueden tener errores importantes. <b>No es un producto sanitario</b>: no sirve para
diagnosticar, prevenir ni tratar lesiones ni para tomar decisiones médicas. Si el vídeo es de menores, el informe se
queda en este ordenador; no lo compartas sin permiso.<ul>%AVISOS%</ul></div>
<div class="kpis">%RESUMEN%</div>
<div class="grid">
 <div><div class="card"><video id="v" src="%VIDEO%" controls muted playsinline></video>
  <div class="ley">Esqueleto: <i style="background:var(--i)"></i>izquierda <i style="background:var(--d)"></i>derecha · círculo en el talón = pie apoyado.
  Pulsa en una gráfica para ir a ese instante.</div></div>
  <h2>Asimetría izquierda/derecha</h2>
  <div class="card tabla"><table><tr><th>Métrica</th><th>Izq.</th><th>Der.</th><th>Asimetría</th><th>n (I/D)</th></tr>%FILAS%</table>
  <p class="ley">Asimetría = |I − D| / media × 100. Fondo amarillo &gt; 8 %, rojo &gt; 15 % (umbrales orientativos para
  fijarse en el vídeo, sin ningún significado médico). Con pocos apoyos la cifra es muy inestable.</p></div>
  <h2>Gestos detectados</h2>
  <div class="card tabla"><table><tr><th>Gesto</th><th>Momentos</th><th style="text-align:left">Medidas</th><th>Vista</th></tr>%GESTOS%</table>
  <p class="ley">Momentos marcados con línea discontinua en las gráficas. Recuerda: de perfil se ven las flexiones y no el
  ángulo frontal de rodilla; de frente, ese ángulo y no las flexiones (las cifras de la vista que no toca no son comparables).</p></div>
  <h2>Apoyos detectados</h2>
  <div class="card tabla"><table><tr><th>Pie</th><th>Inicio (s)</th><th>Contacto (ms)</th><th>Rodilla en contacto</th>
  <th>Rodilla máx.</th><th>Áng. frontal máx.</th><th>Vista</th><th>Conf.</th></tr>%APOYOS%</table>
  <p class="ley">Tiempo de contacto con resolución de un fotograma (±1/fps). El ángulo frontal de rodilla solo se da si el apoyo se ve de frente o de espaldas.</p></div>
 </div>
 <div id="grafs"></div>
</div>
<h2>Cómo leerlo</h2>
<div class="card mut">
<p><b>Flexiones</b> (rodilla, cadera, tobillo, tronco): ángulos en el plano de la imagen. Se parecen a los del plano sagital
solo cuando la cámara ve al jugador de perfil; las zonas sombreadas de las gráficas son fotogramas sin vista lateral, donde
la cifra no es comparable. Rodilla: 0° = extendida. Tobillo: + dorsiflexión, − flexión plantar (aprox., talón-dedo gordo).
Tronco: + inclinado hacia donde avanza.</p>
<p><b>Ángulo frontal de rodilla</b> (en inglés, FPPA): ángulo de la rodilla proyectado en el plano frontal, + hacia dentro. Solo vale con vista frontal o
de espaldas; la línea gruesa marca esos fotogramas.</p>
<p><b>Confianza</b>: la línea fina gris es la confianza del modelo (0–1, escala derecha) para esa articulación; si cae por
debajo de 0,5 la cifra es dudosa. Las series están suavizadas con Savitzky-Golay (≈0,15–0,2 s).</p>
</div>
<script>
const D=%DATOS%;const v=document.getElementById('v');const N=D.fotogramas,fps=D.fps;
const css=n=>getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const G=[["Rodilla (flexión)","rodilla","lat"],["Cadera (flexión)","cadera","lat"],["Tobillo (dorsi + / plantar −)","tobillo","lat"],
 ["Ángulo frontal de rodilla (+ hacia dentro)","valgo","fro"],["Tronco (inclinación)","tronco","lat"]];
const cont=document.getElementById('grafs');const lienzos=[];
G.forEach(([t,k,modo])=>{const d=document.createElement('div');d.className='graf card';d.innerHTML=`<h3>${t}</h3><canvas></canvas>`;cont.appendChild(d);
 const c=d.querySelector('canvas');lienzos.push([c,k,modo]);c.addEventListener('click',e=>{const r=c.getBoundingClientRect();v.currentTime=Math.max(0,Math.min(1,(e.clientX-r.left-36)/(r.width-70)))*(N-1)/fps;});});
function dib(){const t=v.currentTime*fps;lienzos.forEach(([c,k,modo])=>{const r=c.getBoundingClientRect(),dpr=devicePixelRatio||1;c.width=r.width*dpr;c.height=r.height*dpr;
 const g=c.getContext('2d');g.scale(dpr,dpr);const W=r.width,H=r.height,x0=36,x1=W-34,y0=8,y1=H-18;
 const ser=k==='tronco'?[['tronco',css('--fg')]]:[[k+'_i',css('--i')],[k+'_d',css('--d')]];
 let lo=1e9,hi=-1e9;ser.forEach(([s])=>D.series[s].forEach(y=>{if(y!==null){lo=Math.min(lo,y);hi=Math.max(hi,y)}}));
 if(lo>hi){lo=0;hi=1}const pad=(hi-lo)*.1+2;lo-=pad;hi+=pad;
 const X=i=>x0+(x1-x0)*i/(N-1),Y=y=>y1-(y1-y0)*(y-lo)/(hi-lo);
 g.fillStyle=css('--line');D.vista.forEach((vv,i)=>{const ok=modo==='lat'?(vv==='lateral'||vv==='oblicua'):vv==='frontal';if(!ok){g.globalAlpha=.45;g.fillRect(X(i)-.5,y0,(x1-x0)/N+1,y1-y0);}});g.globalAlpha=1;
 g.fillStyle=css('--mut');g.font='11px system-ui';g.textAlign='right';
 for(let j=0;j<=3;j++){const yy=lo+(hi-lo)*j/3;g.fillText(yy.toFixed(0)+'°',x0-4,Y(yy)+4);g.strokeStyle=css('--line');g.beginPath();g.moveTo(x0,Y(yy));g.lineTo(x1,Y(yy));g.stroke();}
 g.textAlign='center';for(let s=0;s<=N/fps;s+=Math.max(1,Math.round(N/fps/8)))g.fillText(s+' s',X(s*fps),H-4);
 const ap={'i':css('--i'),'d':css('--d')};['i','d'].forEach((l,n)=>{g.fillStyle=ap[l];D.apoyos[l].forEach(([a,b])=>{g.globalAlpha=.55;g.fillRect(X(a),y1-4+n*0,X(b)-X(a),3+n*0);});});g.globalAlpha=1;
 ser.forEach(([s,col])=>{const cf=D.confianza[s];if(cf){g.strokeStyle=css('--mut');g.globalAlpha=.5;g.lineWidth=1;g.beginPath();let on=false;cf.forEach((q,i)=>{if(q===null){on=false;return}const yy=y1-(y1-y0)*q;on?g.lineTo(X(i),yy):g.moveTo(X(i),yy);on=true});g.stroke();g.globalAlpha=1;}
  g.strokeStyle=col;g.lineWidth=2;g.beginPath();let on=false;D.series[s].forEach((y,i)=>{if(y===null){on=false;return}on?g.lineTo(X(i),Y(y)):g.moveTo(X(i),Y(y));on=true});g.stroke();});
 g.fillStyle=css('--mut');g.textAlign='left';g.fillText('1',x1+4,y0+8);g.fillText('0',x1+4,y1);
 g.setLineDash([4,3]);g.strokeStyle=css('--mut');g.lineWidth=1;g.textAlign='left';(D.marcas||[]).forEach(([m,txt])=>{g.beginPath();g.moveTo(X(m),y0);g.lineTo(X(m),y1);g.stroke();g.fillText(txt,X(m)+3,y0+10);});g.setLineDash([]);
 g.strokeStyle=css('--fg');g.lineWidth=1.5;g.beginPath();g.moveTo(X(t),y0);g.lineTo(X(t),y1);g.stroke();});}
v.addEventListener('timeupdate',dib);v.addEventListener('seeked',dib);addEventListener('resize',dib);
(function bucle(){if(!v.paused)dib();requestAnimationFrame(bucle)})();dib();
</script></main></body></html>
"""
