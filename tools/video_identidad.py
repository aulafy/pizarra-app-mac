"""Vídeo comparativo sin modificar el análisis de Pizarra."""
import json
from pathlib import Path
import subprocess
import sys
import cv2
import numpy as np
from identidad_intervalos import resolve


INK=(33,24,16)
WHITE=(249,245,235)
MINT=(182,238,71)
ORANGE=(105,178,255)
MUTED=(188,174,151)


def text(im,s,x,y,color=WHITE,size=.6,bold=1):
    cv2.putText(im,s,(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,color,bold,cv2.LINE_AA)


def tag(im,b,name,color,main,offset=(0,0),scale=.5):
    x,y,u,v=[round((k-offset[j%2])*scale) for j,k in enumerate(b)]
    if not main:
        cv2.ellipse(im,((x+u)//2,v),(max(4,(u-x)//2),3),0,0,360,color,1,cv2.LINE_AA)
    else:
        cv2.rectangle(im,(x-2,y-2),(u+2,v+2),INK,4)
        cv2.rectangle(im,(x-2,y-2),(u+2,v+2),color,2)
    fs=.56 if main else .38
    w,h=cv2.getTextSize(name,0,fs,1)[0]
    px=max(1,min(im.shape[1]-w-10,(x+u-w)//2-4))
    py=max(h+9,y-5)
    cv2.rectangle(im,(px,py-h-7),(px+w+8,py),color if main else INK,-1)
    text(im,name,px+4,py-4,INK if main else MUTED,fs)


def encoder(path,width,height,fps):
    return subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24',
        '-s',f'{width}x{height}','-r',str(fps),'-i','-','-vcodec','libx264','-preset','veryfast',
        '-crf','20','-threads','4','-pix_fmt','yuv420p','-movflags','+faststart',str(path)],stdin=subprocess.PIPE)


def render(video,source,out):
    data=json.loads(source.read_text())
    report=resolve(data,out)
    (out/'report.json').write_text(json.dumps(report,indent=2))
    changes={}
    for alias in report['aliases']:
        for f in range(alias['start'],alias['end']+1):
            changes[f,alias['track']]=alias['display']
    v=cv2.VideoCapture(str(video))
    if video.name!=report['video'] or (v.get(3),v.get(4))!=(1920,1080) or abs(v.get(5)-29.97)>.01:
        raise ValueError('Partido incompatible')
    fps=v.get(5)
    canvas=np.full((1200,960,3),INK,np.uint8)
    text(canvas,'01   ANTES    /    Pistas originales',20,32,ORANGE,.68,2)
    text(canvas,'02   DESPUES    /    Revision Molmo3',20,620,MINT,.68,2)
    text(canvas,'Gris: sin cambio      Verde: tramo revisado      # dorsal propuesto      Sin extrapolar fuera de plano',20,1188,MUTED,.49)
    with encoder(out/'cinco_minutos.mp4',960,1200,fps) as enc:
        for f in range(report['frames']):
            ok,frame=v.read()
            if not ok:
                raise OSError(f)
            frame=cv2.resize(frame,(960,540),interpolation=cv2.INTER_AREA)
            s=int(f/fps)
            canvas[:46,650:]=INK
            text(canvas,f'{s//60:02}:{s%60:02}   /   F {f}',720,32,WHITE,.6)
            # Los identificadores se dibujan a la frecuencia de detección.
            # En el cuadro intermedio solo se conserva la etiqueta una imagen.
            t=f if data['boxes'][f] else max(0,f-1)
            rows=[r for r in data['boxes'][t] if r[0]>=0 and data['tracks'][r[0]]['role']=='player']
            rows.sort(key=lambda r:(t,r[0]) in changes)
            for after,y in enumerate((48,636)):
                im=canvas[y:y+540]
                im[:]=frame
                for i,x,y1,u,w,*_ in rows:
                    orig=data['tracks'][i]['label']
                    alias=changes.get((t,i))
                    tag(im,(x,y1,u,w),alias if alias and after else orig,MINT if after else ORANGE,bool(alias))
            enc.stdin.write(canvas.tobytes())
        enc.stdin.close()
        if enc.wait():
            raise OSError('Error de vídeo')
    v.release()


if __name__=='__main__':
    render(*map(Path,sys.argv[1:]))
