"""Control del espacio (web/assets/espacio.js) con lo que ve Pizarra frente a las posiciones exactas del gemelo.

Una muestra cada 10 fotogramas; las dos partes usan el mismo modelo, así que mide el error de detección, equipos y
calibración, no si el modelo describe bien el fútbol.
Uso: python tools/medir_espacio.py CARPETA   (con uploads/gemelo/verdad.json y output/gemelo_juego60s*)
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

ANCHO, ALTO, CENTRO, PASO, MARGEN = 1920, 1080, (52.5, 34.0), 10, 5
JS = r"""const E=require(process.argv[3]), c=JSON.parse(require("fs").readFileSync(process.argv[2]));
const inv=([a,b,c,d,e,f,g,h,i])=>{const A=e*i-f*h,B=-(d*i-f*g),C=d*h-e*g,D=a*A+b*B+c*C;return [A,-(b*i-c*h),b*f-c*e,B,a*i-c*g,-(a*f-c*d),C,-(a*h-b*g),a*e-b*d].map(v=>v/D)};
const D={L:105,W:68}, med=(a,q=.5)=>a.slice().sort((x,y)=>x-y)[Math.floor(q*(a.length-1))];
for(const v of [...new Set(c.map(x=>x.var))]){ const err=[],acu=[],zo=Array.from({length:18},()=>[0,0,0]); let total=0, me=0, mr=0;
 for(const k of c.filter(x=>x.var===v)){ total++;
  const e=E.calcular(k.est,{...D,visto:E.enPlano(k.H,inv(k.H),1920,1080)}), r=E.calcular(k.real,{...D,visto:E.enPlano(k.Hr,inv(k.Hr),1920,1080)});
  if(!e||!r) continue; err.push(Math.abs(e.A-r.A)); me+=e.A; mr+=r.A; let m=0,b=0;
  const ze=E.porZonas(e), zr=E.porZonas(r); ze.forEach((q,i)=>{ if(q!=null&&zr[i]!=null){ zo[i][0]+=q; zo[i][1]+=zr[i]; zo[i][2]++; } });
  e.p.forEach((q,i)=>{const z=r.p[i]; if(!isNaN(q)&&!isNaN(z)){m++; b+=(q>=.5)===(z>=.5)}}); if(m) acu.push(b/m*100); }
 console.log(`${v}: error del reparto ${med(err).toFixed(1)} puntos (p90 ${med(err,.9).toFixed(1)}) · zonas bien asignadas ${med(acu).toFixed(1)} % · media del minuto ${(me/err.length).toFixed(1)} % (real ${(mr/err.length).toFixed(1)} %) · ${err.length} de ${total} instantes`);
 const z=zo.filter(x=>x[2]>=10&&x[2]/total>=.1).map(([a,b,n])=>[100*a/n,100*b/n]), dz=z.map(([a,b])=>Math.abs(a-b)), claras=z.filter(([,b])=>Math.abs(b-50)>=10);
 if(z.length) console.log(`   mapa por zonas (media del minuto): ${z.length} de 18 con dato · error mediano ${med(dz).toFixed(1)} puntos (máx. ${Math.max(...dz).toFixed(1)}) · mismo dominador ${claras.filter(([a,b])=>(a>=50)===(b>=50)).length} de ${claras.length} zonas claras · sentido contrario enseñado ${z.filter(([a,b])=>Math.abs(a-50)>=10&&(a>=50)!==(b>=50)).length}`); }
"""


def campo_a_imagen(pose: dict) -> np.ndarray:
    """Cámara exacta del gemelo. Mundo de Three.js: (largo, altura, ancho); el campo, desde la esquina."""
    cam = np.array(pose["pos"], float)[[0, 2, 1]]
    foco = ALTO / (2 * np.tan(np.deg2rad(pose["fov_v"]) / 2))
    giro = Rotation.from_quat(pose["quat_threejs"]).inv().as_matrix()
    K = np.array([[foco, 0, -ANCHO / 2], [0, -foco, -ALTO / 2], [0, 0, -1]])
    return K @ np.c_[giro[:, 0], giro[:, 2], -giro @ cam] @ np.array([[1, 0, -CENTRO[0]], [0, 1, -CENTRO[1]], [0, 0, 1]])


def reales(fr: list, i: int) -> list[dict]:
    a, b = ({p["id"]: p for p in fr[i + k]["agentes"]} for k in (-MARGEN, MARGEN))
    s = fr[i + MARGEN]["t"] - fr[i - MARGEN]["t"]
    return [dict(team="AB"[p["equipo"]], x=p["x"] + CENTRO[0], y=p["y"] + CENTRO[1],
                 vx=(b[p["id"]]["x"] - a[p["id"]]["x"]) / s, vy=(b[p["id"]]["y"] - a[p["id"]]["y"]) / s) for p in fr[i]["agentes"]]


def vistos(por: list, i: int, fps: float) -> list[dict]:
    out = []
    for g in por:
        if i not in g.index:
            continue
        q = g.loc[i]
        firme = pd.notna(q.speed_kmh) and i - MARGEN in g.index and i + MARGEN in g.index
        a, b = (g.loc[i - MARGEN], g.loc[i + MARGEN]) if firme else (q, q)
        s = 2 * MARGEN / fps
        out.append(dict(team=q.team_label, x=float(q.x), y=float(q.y), vx=float(b.x - a.x) / s, vy=float(b.y - a.y) / s))
    return out


def main(base: Path) -> None:
    fr = json.loads((base / "uploads/gemelo/verdad.json").read_text())["frames"]
    casos = []
    for d in sorted((base / "output").glob("gemelo_juego60s*")):
        fps = json.loads((d / "meta.json").read_text())["fps"]
        t = pd.read_csv(d / "tracks.csv")
        t = t[t.role.isin(["player", "goalkeeper"]) & t.team_label.isin(["A", "B"]) & ~t.estimated.astype(bool)]
        por = [g.drop_duplicates("frame").set_index("frame") for _, g in t.groupby("track_id")]
        with np.load(d / "homs_final.npz") as z:
            Hs = dict(zip(z["frames"].tolist(), z["H"]))
        for i in range(MARGEN, len(fr) - MARGEN, PASO):
            if i in Hs:
                casos.append(dict(var=d.name, est=vistos(por, i, fps), H=np.ravel(Hs[i]).tolist(), real=reales(fr, i),
                                  Hr=np.linalg.inv(campo_a_imagen(fr[i]["camera_pose"])).ravel().tolist()))
    with tempfile.TemporaryDirectory() as tmp:
        js, datos = Path(tmp) / "m.cjs", Path(tmp) / "c.json"
        js.write_text(JS); datos.write_text(json.dumps(casos))
        subprocess.run(["node", str(js), str(datos), str(Path(__file__).resolve().parents[1] / "web/assets/espacio.js")], check=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
