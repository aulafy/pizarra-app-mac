"""Revisión de los fotogramas de control. Cada imagen dura dos segundos."""
from pathlib import Path
import cv2
import numpy as np
import json
import subprocess
import sys

video, controls, geometry, textual, native = map(Path,sys.argv[1:])
out = native.parent
def records(file):
    return {r['frame']:r for r in map(json.loads,file.read_text().splitlines())}

marks = json.loads(controls.read_text())
hom = json.loads(geometry.read_text())
txt, rows = records(textual), records(native)
assert set(map(int,marks)) == set(rows) == set(txt)
cap = cv2.VideoCapture(str(video))
cmd = ['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1280x864',
       '-r','1/2','-i','-','-r','25','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(out/'comparativa.mp4')]
colors = [(255,225,38),(91,239,116),(32,176,255),(223,109,245)]
with subprocess.Popen(cmd,stdin=subprocess.PIPE) as enc:
    for key,mark in marks.items():
        i = int(key)
        cap.set(1,i)
        ok,frame = cap.read()
        assert ok
        im = np.full((864,1280,3),(33,23,15),np.uint8)
        im[68:788] = cv2.resize(frame,(1280,720),interpolation=cv2.INTER_AREA)
        cv2.putText(im,'PIZARRA   /   Cruce de medio campo con la banda opuesta',(28,43),0,.84,(247,247,247),2,cv2.LINE_AA)
        cv2.putText(im,'F '+key,(1110,43),0,.85,(220,220,220),2,cv2.LINE_AA)
        q = np.linalg.solve(np.array(hom[key]['H']).reshape(3,3),[52.5,0,1])
        xy = json.loads(txt[i]['response'])
        points = [np.array(mark)*4/3,q[:2]/q[2]*2/3,
                  np.array(rows[i]['points'][0])*1280/896 if 'native_px' in rows[i] else None,
                  np.array([xy['x'],xy['y']])*1280/896]
        for j,(pt,c,title,value) in enumerate(zip(points,colors,['Control manual','Geometria','Molmo3 nativo','Ollama JSON'],
                [None,txt[i]['geometry_px'],rows[i].get('native_px'),txt[i]['ollama_px']])):
            label = title + ('' if not j else '   sin punto' if value is None else f'   {value:.1f} px')
            cv2.putText(im,label,([25,266,552,926][j],835),0,.69,c,2,cv2.LINE_AA)
            if pt is not None:
                for color,width in [((0,0,0),7),(c,4)]:
                    cv2.circle(im,tuple(np.rint(pt).astype(int)+[0,68]),[17,7,12,12][j],color,width,cv2.LINE_AA)
        if i==2400:
            cv2.imwrite(str(out/'2400.jpg'),im)
        enc.stdin.write(im.tobytes())
    enc.stdin.close()
    assert enc.wait()==0
cap.release()
for table,metric in [(txt,'ollama_px'),(rows,'native_px'),(txt,'geometry_px')]:
    vals = [r[metric] for r in table.values() if metric in r]
    print(metric,len(vals),np.median(vals),sum(v<=10 for v in vals))
print('pares',sum(v['native_px']<txt[k]['ollama_px'] for k,v in rows.items() if 'native_px' in v))
