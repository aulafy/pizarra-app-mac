"""Revisión reproducible de seguimiento por pose y comparación con puntos en imagen."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from analytics.pose_tracks import extract, associate, project, reconcile


def evaluate(frames,refs,width,height):
    details=[]
    for f,teams in refs.items():
        truth=[(x,y,t) for t,players in teams.items() for x,y in players]
        row=frames.get(int(f),[])
        distance=np.array([[np.hypot(x-o['x']*960/width,y-o['y']*540/height)
                            for o in row] for x,y,_ in truth])
        # Maximizar el número de aciertos dentro de 12 píxeles, sin duplicados.
        matches={i:j for i,j in zip(*linear_sum_assignment(np.where(distance<=12,distance,1e5)))
                 if distance[i,j]<=12}
        for i,(x,y,t) in enumerate(truth):
            j=matches.get(i)
            details.append(dict(frame=f,x=x,y=y,team=t,found=j is not None,
                                assigned=row[j]['team'] if j is not None else None,
                                error=round(distance[i,j],2) if j is not None else None))
    found=[o for o in details if o['found']]
    return dict(total=len(details),found=len(found),correct=sum(o['team']==o['assigned'] for o in found),
                unsure=sum(o['assigned']=='?' for o in found),
                median_px=float(np.median([o['error'] for o in found])) if found else None),details


def baseline(src,refs):
    roles={}
    with (src/'tracks.csv').open() as fh:
        for t in csv.DictReader(fh):
            if t['frame'] in refs:
                roles[t['frame'],t['track_id']]=t['team_label']
    frames={int(f):[] for f in refs}
    with (src/'detections.csv').open() as fh:
        for b in csv.DictReader(fh):
            if b['frame'] not in refs or int(b['cls']) not in (1,2,3):
                continue
            label=roles.get((b['frame'],b['track_id']))
            if not label:
                label='R' if b['cls']=='3' else {'0':'A','0.0':'A','1':'B','1.0':'B'}.get(b['team_vote'],'?')
            frames[int(b['frame'])].append(dict(x=float(b['foot_x_px']),y=float(b['foot_y_px']),team=label))
    return frames


def render(video,meta,frames,output):
    w,h=meta['width'],meta['height']
    cap=cv2.VideoCapture(str(video))
    cap.set(1,meta['first'])
    colors={'A':(255,255,255),'B':(22,225,255),'R':(234,221,69),'?':(170,170,170)}
    proc=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24',
        '-s',f'{w}x{h}','-r',str(meta['fps']),'-i','-','-c:v','libx264','-preset','veryfast',
        '-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',str(output/'seguimiento.mp4')],stdin=subprocess.PIPE)
    try:
        for f in range(meta['first'],meta['stop']):
            ok,im=cap.read()
            if not ok:
                raise IOError(f)
            for o in frames.get(f,[]):
                pt=(round(o['x']),round(o['y'])+3)
                for color,width in [((36,25,11),6),(colors[o['team']],3)]:
                    cv2.ellipse(im,pt,(18,6),0,0,360,color,width,cv2.LINE_AA)
            if f-meta['first'] in (124,264,480):
                cv2.imwrite(str(output/f'pose-{f}.jpg'),cv2.resize(im,(1280,720),interpolation=cv2.INTER_AREA))
            proc.stdin.write(im.tobytes())
    finally:
        cap.release()
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Falló la codificación de vídeo")


def make_viewer(video,meta,frames,folder):
    subprocess.run(["ffmpeg","-v","error","-y","-ss",str(meta["first"]/meta["fps"]),
                    "-i",str(video),"-frames:v",str(meta["stop"]-meta["first"]),"-an",
                    "-c:v","libx264","-preset","veryfast","-crf","17","-pix_fmt","yuv420p",
                    "-movflags","+faststart",str(folder/"original.mp4")],check=True)
    view=Path(__file__).with_name("pose_view.html").read_text()
    params={k:meta[k] for k in ("first","stop","width","height","fps")}
    view=view.replace("__META__",json.dumps(params)).replace("__DATA__",json.dumps(frames))
    (folder/"index.html").write_text(view)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('video',type=Path)
    p.add_argument('folder',type=Path)
    p.add_argument('--refs',type=Path)
    p.add_argument('--history',type=Path)
    p.add_argument('--white-yellow',action='store_true')
    a=p.parse_args()
    meta=json.loads((a.folder/'meta.json').read_text())
    raw=dict(map(json.loads,(a.folder/'poses.jsonl').read_text().splitlines()))
    if sorted(raw)!=list(range(meta['first'],meta['stop'],meta['step'])) or a.video.name!=meta['video']:
        raise ValueError('Escaneo incompleto o vídeo distinto')
    offsets,cuts,obs=extract(a.video,meta,raw,a.white_yellow)
    paths=associate(obs,cuts,meta['fps'])
    paths=reconcile(paths,cuts,meta['fps'])
    frames=project(paths,offsets)
    (a.folder/'tracks.json').write_text(json.dumps(frames))
    print('cortes',len(cuts),'tramos',len(paths),flush=True)
    if a.refs:
        refs=json.loads(a.refs.read_text())
        methods={'pose':frames}
        if a.history:
            methods['anterior']=baseline(a.history,refs)
        for label,rows in methods.items():
            summary,details=evaluate(rows,refs,meta['width'],meta['height'])
            print(label,summary,flush=True)
            (a.folder/(label+'.json')).write_text(json.dumps(dict(summary=summary,details=details),indent=2))
    render(a.video,meta,frames,a.folder)
    make_viewer(a.video,meta,frames,a.folder)
