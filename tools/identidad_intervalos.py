"""Revisión local de cortes entre pistas. Nunca reescribe detecciones o estadísticas."""
from collections import defaultdict
import json
from pathlib import Path
import cv2
import numpy as np


def players(data,n):
    ids=defaultdict(dict)
    for f,row in enumerate(data['boxes'][:n]):
        for i,x,y,u,v,*_ in row:
            if i>=0 and data['tracks'][i]['role']=='player':
                ids[i][f]=np.array([x,y,u,v])
    return ids


def candidates(data,n):
    ids=players(data,n)
    def cx(b):return (b[0]+b[2])/2
    def cy(b):return (b[1]+b[3])/2
    def h(b):return b[3]-b[1]
    def edge(b):return min(b[0],1920-b[2])
    def dist(b,c):return np.hypot(cx(b)-cx(c),cy(b)-cy(c))
    events=[]
    for i,t in ids.items():
        if len(t)<7:
            continue
        a=max(t)
        b=t[a]
        for j,u in ids.items():
            g=min(u)
            c=u[g]
            if not 0<g-a<320 or len(u)<7 or data['tracks'][i]['team']!=data['tracks'][j]['team']:
                continue
            if not .6<h(b)/h(c)<1.65:
                continue
            if max(edge(b),edge(c))<130 and abs(cx(b)-cx(c))<200 and abs(cy(b)-cy(c))<h(b)*1.8:
                kind='edge'
            elif g-a<32 and dist(b,c)<h(b)*2:
                close=any(dist(b,z[1:])<h(b)*1.25 for z in data['boxes'][a] if z[0]!=i)
                kind='cross' if close else 'gap'
            else:
                continue
            events.append([kind,i,j,a,g,int(min(h(b),h(c))),round(float(dist(b,c)/h(b)),2)])
    return sorted(events,key=lambda e:-e[5])


def prepare(data,video,out,anchors,n=8991):
    """Perfil 1080p a 29,97 fps. Las anclas son recortes seleccionados sin indicar el dorsal."""
    v=cv2.VideoCapture(str(video))
    if (v.get(3),v.get(4))!=(1920,1080) or abs(v.get(5)-29.97)>.01 or video.name!=data['meta']['video']:
        raise ValueError('Vídeo incompatible')
    out.mkdir(exist_ok=False)
    ids=players(data,n)
    events=candidates(data,n)
    need=defaultdict(list)
    for k,e in enumerate(events):
        for side,i in enumerate(e[1:3]):
            t=ids[i]
            sample=sorted(t,reverse=not side)[::max(1,min(9,(len(t)-1)//3))][:4]
            for m,f in enumerate(sample):
                need[f].append((f'p{k}',4+m if side else 3-m,i))
    for name,(i,f) in anchors.items():
        if not name.isalnum() or f not in ids[i]:
            raise ValueError(name)
        for m,t in enumerate((f-6,f-2,f,f+4)):
            need[min(ids[i],key=lambda k:abs(k-t))].append(('num'+name,m,i))
    panels={}
    for f in range(n):
        if not v.grab():
            raise OSError(f)
        if f not in need:
            continue
        im=v.retrieve()[1]
        for name,pos,i in need[f]:
            x,y,u,w=ids[i][f]
            digit=name.startswith('num')
            width,height,count=(188,292,4) if digit else (100,150,8)
            dx,dy=(12,8) if digit else (7,4)
            bottom=w+(5 if digit else 4)
            crop=im[max(y-dy,0):bottom,max(x-dx,0):u+dx]
            panel=panels.setdefault(name,np.zeros((height,width*count,3),np.uint8))
            panel[:,pos*width:(pos+1)*width]=cv2.resize(crop,(width,height),interpolation=cv2.INTER_CUBIC if digit else cv2.INTER_LINEAR)
    v.release()
    for name,panel in panels.items():
        if name.startswith('p'):
            panel[:,398:402]=255
        cv2.imwrite(str(out/(name+'.jpg')),panel)
    (out/'events.json').write_text(json.dumps(events))
    (out/'anchors.json').write_text(json.dumps(anchors))


def interval(rows,frame,gap=12):
    times=sorted(rows)
    p=q=times.index(frame)
    while p>0 and times[p]-times[p-1]<=gap:
        p-=1
    while q+1<len(times) and times[q+1]-times[q]<=gap:
        q+=1
    return times[p],times[q]


def support(result,crop,ids,e):
    """Exigir el mismo ID dentro de las cajas originales a ambos lados del corte."""
    frames=crop['frames']
    if result['samples']!=list(range(len(frames))):
        return False,[0,0]
    hits=defaultdict(lambda:[set(),set()])
    for row in result['elements']:
        if row['type']!='video_tracks':
            continue
        for t,(x,y),key in zip(row['timestamps'],row['points'],row['object_ids'],strict=True):
            if key<0 or abs(2*t-round(2*t))>.01 or not 0<=round(2*t)<len(frames):
                continue
            x*=crop.get('scale_x',1)
            y*=crop.get('scale_y',1)
            f=frames[round(2*t)]
            side=int(f>e[3])
            a,b,c,d=ids[e[1+side]][f]
            if a<=x+crop['x']<=c and b<=y+crop['y']<=d:
                hits[key][side].add(f)
    counts=max(([len(a),len(b)] for a,b in hits.values()),key=min,default=[0,0])
    return counts[0]>=5 and counts[1]>=6,counts


def resolve(data,out,n=8991):
    """Alias locales conservadores. No se asigna nada durante la ausencia."""
    def read(name):
        return json.loads((out/(name+'.json')).read_text())
    ids=players(data,n)
    events=read('events')
    if candidates(data,n)!=events:
        raise ValueError('Resultados de otro análisis')
    numbers=defaultdict(set)
    for name,(i,f) in read('anchors').items():
        digit=(out/f'num{name}.txt').read_text().strip()
        if digit.isdecimal() and 0<int(digit)<100:
            key=(i,*interval(ids[i],f))
            numbers[key].add(int(digit))
    changes={k:str(next(iter(v))) for k,v in numbers.items() if len(v)==1}
    audit=[]
    for k,e in enumerate(events):
        vote=read('vote'+str(k))
        if vote['event']!=e:
            raise ValueError('Recorte de otro corte')
        verdict=vote['answer'].upper().strip(' .\n*')
        record=dict(index=k,verdict=verdict,status='unresolved')
        audit.append(record)
        if e[0]!='cross':
            # Una equipación compatible no identifica por sí sola a un compañero.
            continue
        ok,counts=support(read('track'+str(k)),read('crop'+str(k)),ids,e)
        record['baseline_hits']=counts
        if (out/f'seeded{k}.json').exists():
            ok,counts=support(read('seeded'+str(k)),read('initial'+str(k)),ids,e)
            record['seeded']=True
        record['hits']=counts
        if not ok or verdict!='SAME':
            continue
        a,b=((i,*interval(ids[i],f)) for i,f in zip(e[1:3],e[3:5]))
        digits=numbers[a]|numbers[b]
        if len(digits)>1 or (not digits and e[4]-e[3]>4):
            continue
        # La continuidad solo se extiende por los dos fragmentos inmediatos.
        changes[b]=changes[a]=str(next(iter(digits))) if digits else f'C{k:02d}'
        record['status']='linked'
    for k,(i,s,t) in enumerate(list(changes)):
        for j,u,v in list(changes)[k+1:]:
            left,right=(i,s,t),(j,u,v)
            if (max(s,u)<=min(t,v) and changes[left]==changes[right]
                    and data['tracks'][i]['team']==data['tracks'][j]['team']):
                raise ValueError('Identidad simultánea incompatible')
    aliases=[dict(track=i,start=s,end=t,original=data['tracks'][i]['label'],
                  display=data['tracks'][i]['team']+'#'+value if value.isdecimal() else value)
             for (i,s,t),value in changes.items()]
    for row in aliases:
        i=row['track']
        row['focus']=next((f for j,f in read('anchors').values()
                           if i==j and row['start']<=f<=row['end']),row['start'])
        row['box']=ids[i][row['focus']].tolist()
    return dict(video=data['meta']['video'],frames=n,aliases=aliases,review=audit)
