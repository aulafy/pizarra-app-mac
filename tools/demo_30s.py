"""Reproducción de 30 s del análisis histórico regional. Solo lectura sobre el original."""
import csv
import json
import subprocess
import sys
from pathlib import Path
from collections import defaultdict, Counter
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

base,out=map(Path,sys.argv[1:3])
out.mkdir(exist_ok=True,parents=True)
mid="p20261121_144113_c438"
src=base/"output"/mid
meta=json.loads((src/"meta.json").read_text())
fps=meta["fps"]
start=78
first=round(start*fps)
frames=[round((start+i/30)*fps) for i in range(900)]
last=frames[-1]
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pandas as pd
from analytics.metrics import possession
from analytics.ball_jumps import mask_jumps
review=out/"revision"
review.mkdir(exist_ok=True)
data=pd.read_csv(src/"ball.csv")
valid_frames=set(np.load(src/"homs_final.npz")["frames"])
jumps=mask_jumps(data,fps,valid_frames)
# No volver a interpolar las posiciones descartadas.
pending=[]
owners,actions=possession(pd.read_csv(src/"tracks.csv"),data,fps,valid_frames-jumps,review=pending)
pending=[e for e in pending if first<=e["frame"]<=last]
(review/"pendientes.json").write_text(json.dumps(pending,indent=2))
for name,table in (("ball",data),("possession",owners),("events",actions)):
    table.to_csv(review/(name+".csv"),index=False)
def read(name):
    folder=review if name in ("ball","possession","events") else src
    with (folder/(name+".csv")).open() as fh:
        for r in csv.DictReader(fh):
            f=int(r["frame"])
            if first-3<=f<=last+3:
                yield f,r
tracks=defaultdict(dict)
boxes=defaultdict(dict)
for f,t in read("tracks"):
    if t["role"] in ("player","goalkeeper") and t["team_label"] in ("A","B"):
        tracks[f][t["track_id"]]=t
for f,b in read("detections"):
    if float(b["conf"])<.32 or int(b["cls"]) not in (1,2): continue
    boxes[f][b["track_id"]]=np.array([float(b[k]) for k in ("x1","y1","x2","y2")])
ball=dict(read("ball"))
ids={k:t for row in tracks.values() for k,t in row.items()}
for row in boxes.values():
    for k in row:
        ids.setdefault(k,dict(team_label=None,role="player"))
keys=list(ids)
indices={k:i for i,k in enumerate(keys)}
raw=[[ [indices[k],*b] for k,b in boxes[f].items() if k in indices] for f in range(first,last+1)]
js=Path(__file__).resolve().parents[1]/"web/assets/continuidad.js"
result=json.loads(subprocess.check_output(["node","-e", """
const run=require(process.argv[1]);
const [raw,tracks,fps,xy]=JSON.parse(require('fs').readFileSync(0,'utf8'));
const {extra}=run(raw,tracks,fps);
const rows=raw.map((row,f)=>new Map([...row,...(extra.get(f)||[])].map(([i,...b])=>[i,b])));
const stable=rows.map((row,f)=>Array.from(row,([i,b])=>[i,
  run.suavizarVista(f,g=>rows[g]?.get(i),fps),
  run.suavizarVista(f,g=>xy[g]?.[i],fps,true)]));
console.log(JSON.stringify({extra:[...extra],stable}));
""",str(js)],input=json.dumps([raw,[dict(team=t["team_label"],role=t["role"]) for t in ids.values()],fps,
    [{indices[k]:[float(t["x"]),float(t["y"])] for k,t in tracks[f].items()} for f in range(first,last+1)]]).encode()))
from analytics.kit_review import inspect_kits
kits=inspect_kits(base/"uploads"/meta["video"],boxes,first,last,fps)
stable={(first+g,keys[i]):(np.array(b),xy) for g,row in enumerate(result["stable"]) for i,b,xy in row}
def kit(f,k):
    return {"white":"A","yellow":"B","ref":"R"}.get(kits.get((f,k)),"?")
from analytics.live_reid import visual_links
links,scores=visual_links(pd.read_csv(src/"detections.csv").query("@first<=frame<=@last"),
                          pd.read_csv(src/"tracks.csv"),fps,base/"uploads"/meta["video"],
                          Path(__file__).resolve().parents[1]/"models/reid_st2.pt")
print(links,flush=True)
(review/"reid.json").write_text(json.dumps(dict(links=links,scores=scores),indent=2))
fills={(first+g,keys[i]):np.array(b) for g,row in result["extra"] for i,*b in row}
(out/"revision"/"continuidad.json").write_text(json.dumps(result))
def jitter(data):
    return round(float(np.mean([np.linalg.norm(data[f-1,k]-2*v+data[f+1,k])
        for (f,k),v in data.items() if (f-1,k) in data and (f+1,k) in data])),3)
before={(f,k):boxes[f].get(k,fills.get((f,k))) for f,k in stable}
def feet(b): return np.array([(b[0]+b[2])/2,b[3]])
stats=dict(raw_px=jitter({p:feet(b) for p,b in before.items()}),
           smooth_px=jitter({p:feet(b) for p,(b,xy) in stable.items()}),
           kit=Counter(kit(f,k) for f,k in stable))
print(stats,flush=True)
(review/"estabilidad.json").write_text(json.dumps(stats))
# No prolongar la interpolación parcial que aplicaba el análisis antiguo.
anchors=[f for f,b in ball.items() if b["detected"]=="True"]
valid=set(anchors)
for a,b in zip(anchors,anchors[1:]):
    if b-a<=13:
        valid.update(range(a,b+1))
pos=dict(read("possession"))
events=[(f,e) for f,e in read("events") if first<=f<=last]

colors={"A":"#eff6ff","B":"#ffdc45"}
names={"A":"CD Maspalomas","B":"UD Las Palmas C"}
mint="#69efbd"
muted="#a5bbbe"
white="#f4f9fa"
bg="#08141c"
card="#10242e"
@lru_cache(None)
def font(size,bold):
    return ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial"+(" Bold" if bold else "")+".ttf",size)
def text(x,y,s,size=18,color=white,bold=False,anchor="lm"):
    d.text((x,y),s,font=font(size,bold),fill=color,anchor=anchor)
def panel(x,y,w,h):
    d.rounded_rectangle((x,y,x+w,y+h),16,fill=card)
def clock(t):
    return f"{int(t)//60:02}:{int(t)%60:02}"
def pitch(x,y):
    return (1140+x*4,146+y*4)
def circle(x,y,r,fill,outline,width=2):
    d.ellipse((x-r,y-r,x+r,y+r),fill=fill,outline=outline,width=width)
def point(t):
    return pitch(float(t["x"]),float(t["y"]))
valid.difference_update(jumps)
proc=subprocess.Popen(["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s","1600x900","-r","30","-i","-","-c:v","libx264","-preset","veryfast","-crf","18","-pix_fmt","yuv420p","-movflags","+faststart",str(out/"pizarra-30s.mp4")],stdin=subprocess.PIPE)
cap=cv2.VideoCapture(str(base/"uploads"/meta["video"]))
cap.set(1,first)
counts=Counter()
last_read=-1
for i,f in enumerate(frames):
    if last_read!=f:
        ok,img=cap.read()
        if not ok or round(cap.get(1))!=f+1: raise IOError(f)
        last_read=f
        counts[pos[f]["team"]]+=1
        counts["measured"]+=ball[f]["detected"]=="True"
    im=Image.new("RGB",(1600,900),bg)
    im.paste(Image.fromarray(cv2.cvtColor(cv2.resize(img,(1088,612),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)),(24,84))
    d=ImageDraw.Draw(im)
    text(24,43,"PIZARRA",32,mint,True)
    text(208,44,"CD Maspalomas   /   UD Las Palmas C",25,white,True)
    text(1095,44,"FÚTBOL REGIONAL    •    F11",16,muted,True,"rm")
    text(1132,44,"TIEMPO DE VÍDEO",15,muted,True)
    text(1576,44,clock(start+i/30),33,white,True,"rm")
    panel(1128,84,448,395)
    text(1142,113,"CAMPO EN VIVO",18,mint,True)
    text(1560,113,"105 × 68 m",16,muted,False,"rm")
    for n in range(10):
        d.rectangle((1140+n*42,146,1182+n*42,418),fill=("#17513f","#195942")[n%2])
    line="#92bcaa"
    d.rectangle((1140,146,1560,418),outline=line)
    d.line((1350,146,1350,418),line)
    circle(1350,282,36,None,line,1)
    for side in (0,1):
        for length,width in [(16.5,40.32),(5.5,18.32)]:
            x=1140 if not side else 1560-length*4
            d.rectangle((x,282-width*2,x+length*4,282+width*2),outline=line)
        circle(1516 if side else 1184,282,2,line,line)
    visible=Counter()
    for k in keys:
        if (f,k) not in stable: continue
        b,xy=stable[f,k]
        team=kit(f,k)
        if team=="R" or (team=="?" and k not in tracks[f]): continue
        if b[3]-b[1]<40 or not any((f+j,k) in stable for j in (-4,4)): continue
        visible[team]+=1
        color=colors.get(team,"#abb5bd")
        if xy and 0<=xy[0]<=105 and 0<=xy[1]<=68:
            x,y=pitch(*xy)
            circle(x,y,6,color if team!="?" else "#154433",color,2)
        x1,y1,x2,y2=b*(1088/1920)+[24,84,24,84]
        u=(x1+x2)/2
        d.ellipse((u-12,y2-4,u+12,y2+4),outline=bg,width=4)
        d.ellipse((u-12,y2-4,u+12,y2+4),outline=color,width=2)
    b=ball[f] if f in valid else dict(detected="False",x_px="")
    seen=b["detected"]=="True"
    if b["x_px"] and b["y_px"]:
        x=24+float(b["x_px"])*1088/1920
        y=84+float(b["y_px"])*1088/1920
        circle(x,y,10,None,"#ff65b6" if seen else "#c5a6bf",2)
        if b["x"] and b["y"] and 0<=float(b["x"])<=105 and 0<=float(b["y"])<=68:
            circle(*point(b),6,"#ff65b6" if seen else None,"#ff65b6",2)
    text(1142,447,"Posiciones suavizadas · Gris sin equipo",16,white)
    text(1558,447,"Balón",16,"#ff65b6",True,"rm")
    panel(1128,493,448,203)
    text(1146,520,"EQUIPACIONES EN PLANO",17,mint,True)
    tot=counts["A"]+counts["B"]
    for j,key in enumerate("AB?"):
        y=555+j*34
        color=colors.get(key,muted)
        circle(1153,y,6,color,color)
        text(1171,y,names.get(key,"Sin equipo fiable"),19,color,True)
        text(1555,y,str(visible[key]),21,color,True,"rm")
    text(1146,668,"Identidades individuales sin verificar",17,muted)
    panel(24,712,1088,164)
    text(44,741,"REVISIÓN DE VÍDEO",16,mint,True)
    recent=[(fr,e) for fr,e in events if fr<=f]

    doubt=[e for e in pending if 0<=f-e["frame"]<1.6*fps]
    if doubt:
        reason={"salto":"salto de posición","sin_balon":"balón oculto","disputa":"disputa"}[doubt[-1]["reason"]]
        title="Jugada pendiente de revisión · "+reason
    elif any(f-1.6*fps<=j<=f for j in jumps):title="Salto descartado · pase sin confirmar"

    elif recent and f-recent[-1][0]<3*fps:
        fr,e=recent[-1]
        title=("Posible pase" if e["type"]=="pass" else "Posible pérdida")+" · verificar en vídeo"
    else:title="Seguimiento de jugadores y balón"
    text(44,777,title,26,white,True)
    text(1090,742,"BALÓN   "+("DETECTADO" if seen else "INTERPOLADO" if b["x_px"] else "SIN LOCALIZAR"),15,"#ff90c6",True,"rm")
    text(1090,777,f"{(i+1)/30:04.1f} / 30 s",18,muted,False,"rm")
    d.line((46,815,1089,815),"#38505d",5)
    d.line((46,815,46+1043*i/899,815),mint,5)
    for fr,e in events:
        xx=46+1043*(fr-first)/(last-first)
        circle(xx,815,6,colors[e["team"]] if e["type"]=="pass" else "#ff906d",bg)
    for event in pending:
        circle(46+1043*(event["frame"]-first)/(last-first),815,6,"#efa958",bg)
    circle(46+1043*i/899,815,7,white,bg)
    text(44,850,"Aros por equipación   /   Gris = equipo incierto   /   Naranja = revisar   /   Coral = posible pérdida",17,muted)
    panel(1128,712,448,164)
    text(1146,741,"PROPUESTAS DEL CLIP",16,mint,True)
    for j,(label,val) in enumerate([("Pases",sum(e["type"]=="pass" for _,e in recent)),("Pérdidas",sum(e["type"]=="turnover" for _,e in recent)),("Vídeo con balón detectado",f'{100*counts["measured"]/(f-first+1):.0f} %')]):
        text(1146,778+34*j,label,18,white)
        text(1554,778+34*j,str(val),20,white,True,"rm")
    if i==135:im.save(out/"vista.jpg",quality=94)
    proc.stdin.write(im.tobytes())
cap.release()
proc.stdin.close()
assert proc.wait()==0
print(counts,first,last)
html=Path(__file__).with_suffix(".html").read_text()
html=html.replace("{{eventos}}",f"Pases propuestos {sum(e['type']=='pass' for _,e in events)} · Pérdidas propuestas {sum(e['type']=='turnover' for _,e in events)} · Por revisar {len(pending)}").replace("{{tiempo}}",f"{tot/fps:.1f}".replace(".",","))
buttons = "".join(
    f'<button data-t="{max(0,e["release_s"]-start-.6):.2f}">Revisar {clock(e["time_s"]-start)}</button>'
    for e in pending)
(out/"index.html").write_text(html.replace("{{pendientes}}",buttons))
