"""Comparación sincronizada de proyecciones C09 y C14 en el vídeo original."""
import json
from pathlib import Path
import subprocess
import sys
import cv2
import numpy as np


def panel(frame,H,title,status,color):
    im = frame.copy()
    if H is not None:
        matrix = np.linalg.inv(np.array(H).reshape(3,3))
        t = np.linspace(0,2*np.pi,160)
        circle = np.stack([52.5+9.15*np.cos(t),34+9.15*np.sin(t)],axis=1)
        for line in (circle,[[52.5,0],[52.5,68]],[[0,0],[105,0]]):
            q = cv2.perspectiveTransform(np.float64([line]),matrix)[0]
            xy = np.rint((q+.5)*[960/frame_width,540/frame_height]-.5).astype('int32')
            cv2.polylines(im,[xy],False,(24,37,43),4,cv2.LINE_AA)
            cv2.polylines(im,[xy],False,color,2,cv2.LINE_AA)
    bar = np.full((48,960,3),(30,24,16),np.uint8)
    cv2.putText(bar,title,(22,32),0,.7,(245,245,245),2,cv2.LINE_AA)
    cv2.putText(bar,status,(400,32),0,.68,color,2,cv2.LINE_AA)
    return np.vstack([bar,im])


if __name__ == '__main__':
    video,comparison,dest = map(Path,sys.argv[1:4])
    r = json.loads(comparison.read_text())['review']
    new = json.loads((dest/'added.json').read_text())
    baseline = json.loads(Path(sys.argv[4]).read_text()) if len(sys.argv)>4 else {}
    cap = cv2.VideoCapture(str(video))
    frame_width,frame_height = cap.get(3),cap.get(4)
    if video.stem != r['clip'] or (frame_width,frame_height)!=(r['width'],r['height']):
        raise ValueError('Partido incompatible')
    cap.set(1,r['start'])
    cmd = ['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','960x1176',
           '-r',str(r['fps']),'-i','-','-c:v','libx264','-preset','veryfast','-crf','17',
           '-pix_fmt','yuv420p','-movflags','+faststart',str(dest/'comparacion.mp4')]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as encoder:
        for i in range(r['start'],r['end']+1):
            ok,frame = cap.read()
            if not ok:
                raise OSError(i)
            image = cv2.resize(frame,(960,540),interpolation=cv2.INTER_AREA)
            old = r['rows'].get(str(i),{}).get('robust')
            old = baseline.get(str(i),{}).get('H',old)
            candidate = new.get(str(i),{}).get('H')
            label = 'Base' if old else 'Sin proyeccion'
            color = (245,209,75) if old else (92,157,255)
            top = panel(image,old,'01   ANTES',label,color)
            bottom = panel(image,candidate or old,'02   PRUEBA  /  F '+str(i),
                           ('Circulo ajustado' if old else 'Recuperada - estimacion') if candidate else label,
                           (135,245,103) if candidate else color)
            pair = np.vstack([top,bottom])
            if i==2400:
                cv2.imwrite(str(dest/'2400.jpg'),pair)
            encoder.stdin.write(pair.tobytes())
        encoder.stdin.close()
        if encoder.wait():
            raise OSError('Error de codificación')
    cap.release()
