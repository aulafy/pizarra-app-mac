"""Comparativa de C06 en MP4, con huecos explícitos y sin alterar el original."""
import argparse
import json
from pathlib import Path
import subprocess
import cv2
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video')
    parser.add_argument('report',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--start',type=int,required=True)
    parser.add_argument("--baseline",type=Path)
    p = parser.parse_args()
    data = json.loads(p.report.read_text())
    baseline = json.loads(p.baseline.read_text()) if p.baseline else None
    if baseline and any(baseline[k]!=data[k] for k in ('start','end','samples','fps')):
        parser.error('Los intervalos de comparación no coinciden')
    v = cv2.VideoCapture(p.video)
    if data.get('start',p.start)!=p.start or p.start+data['samples']>int(v.get(7)) or abs(v.get(5)-data['fps'])>.01:
        parser.error('El vídeo o el intervalo no coinciden con el análisis')
    v.set(1,p.start)
    direct = set(data['direct_frames'])
    extended = {i for gap in data.get('gaps',[]) if gap['added'] and gap['right']-gap['left']>data['fps'] for i in range(gap['left']+1,gap['right'])}
    cmd = ['ffmpeg','-loglevel','error','-n','-f','rawvideo','-pixel_format','bgr24',
           '-video_size','960x1200','-framerate',str(data['fps']),'-i','-',
           '-vcodec','libx264','-preset','veryfast','-crf','18','-pix_fmt','yuv420p',
           '-movflags','+faststart',str(p.output)]
    t = np.linspace(0,2*np.pi,361)
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as encoder:
        for i in range(p.start,p.start+data['samples']):
            ok,frame = v.read()
            if not ok:
                raise OSError(i)
            image = cv2.resize(frame,(960,540),interpolation=cv2.INTER_AREA)
            canvas = np.full((1200,960,3),(29,21,15),np.uint8)

            for y,key,title in [(0,'initial','Deteccion directa'),(600,'smooth','Seguimiento y suavizado')]:
                row = data['calibration'].get(str(i))
                panel = image.copy()
                valid = row and (i in direct or y)
                color = (100,245,170) if i in direct else (0,185,255)
                status = 'Directa' if i in direct else 'Estimada'
                if i in extended:
                    status = 'Estimada >1 s'
                if baseline and not y:
                    title = 'C07   /   Calibracion local'
                    row = baseline['calibration'].get(str(i))
                    valid = row is not None
                    key = 'smooth'
                    status = 'Directa' if i in baseline['direct_frames'] else 'Interpolada'
                    color = (100,245,170) if i in baseline['direct_frames'] else (0,185,255)
                if y and 'provenance' in data:
                    title = 'C08   /   Referencias del partido'
                    if str(i) in data['provenance']:
                        status,color = 'Transferida',(255,220,80)
                    else:
                        status = 'Interpolada'
                if valid:
                    H = np.array(row[key])
                    for Y in [0,68]:
                        a,b,c = np.array([0,1,-Y]) @ H
                        if abs(b)>1e-8:
                            cv2.line(panel,(0,round(-c/b)),(959,round(-(959*a+c)/b)),color,2,cv2.LINE_AA)
                    for x,yy in [(52.5+9.15*np.cos(t),34+9.15*np.sin(t)),([52.5]*2,[0,68])]:
                        q = np.linalg.solve(H,np.array([x,yy,np.ones(len(x))]))
                        if q[2].min()*q[2].max()>0:
                            pts = np.rint(q[:2]/q[2]).T.astype(np.int32)
                            cv2.polylines(panel,[pts],False,color,2,cv2.LINE_AA)
                else:
                    status,color = 'Sin calibracion',(160,160,180)
                cv2.putText(canvas,title,(20,y+38),0,.83,(246,246,243),2,cv2.LINE_AA)
                cv2.putText(canvas,f'{i}  |  {status}',(600,y+38),0,.73,color,2,cv2.LINE_AA)
                canvas[y+60:y+600] = panel
            encoder.stdin.write(canvas.tobytes())
    v.release()
    if encoder.returncode:
        raise RuntimeError(encoder.returncode)


if __name__ == '__main__':
    main()
