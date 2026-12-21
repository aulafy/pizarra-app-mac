"""C03. Distancia en píxeles de marcas de arco a la circunferencia proyectada."""
import argparse
import json
from pathlib import Path
import sys
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analytics.arcfit import fit_arc
from analytics.midline import align_midline, foreground_stripe


def circle(H, length, width, radius):
    angle = np.linspace(0, 2*np.pi, 4097)
    field = np.column_stack((length/2 + radius*np.cos(angle),
                             width/2 + radius*np.sin(angle), np.ones(len(angle))))
    projected = field @ np.linalg.inv(H).T
    if np.min(projected[:,2])*np.max(projected[:,2]) <= 0:
        return None
    return projected[:,:2]/projected[:,2:]


def distances(points, arc):
    start, delta = arc[:-1], np.diff(arc, axis=0)
    diff = points[:,None,:] - start
    t = np.sum(diff*delta, axis=2)/np.maximum(np.sum(delta**2, axis=1), 1e-12)
    return np.linalg.norm(diff - t.clip(0,1)[:,:,None]*delta, axis=2).min(axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('video','reference','marks','out'):
        parser.add_argument(name, type=Path)
    parser.add_argument("--fit",action="store_true")
    p = parser.parse_args()
    ref = json.loads(p.reference.read_text())
    length,width = ref['meta']['pitch_m']
    radius = ref['meta']['profile']['centre_radius']
    cap = cv2.VideoCapture(str(p.video))
    rows, panels = [], []
    for key, marks in json.loads(p.marks.read_text()).items():
        f = int(key)
        cap.set(1, f)
        ok, image = cap.read()
        if not ok or f % ref['homs']['step']:
            raise ValueError(f)
        h,w = image.shape[:2]
        baseline = ref['homs']['H'][f//ref['homs']['step']]
        row = dict(frame=f, before=None, after=None)
        rows.append(row)
        if baseline is None:
            continue
        H = np.array(baseline).reshape(3,3)
        stripe = foreground_stripe(image)
        candidate = (fit_arc(image,stripe,H,length,width,radius) if p.fit else
                     align_midline(stripe,H,length,(w,h)))
        # Anotaciones en recorte 960x150 con origen (0,120) en imagen 960x540.
        points = (np.array(marks)+[.5,120.5])*[w/960,h/540]-.5
        panel = cv2.resize(image,(960,540))[120:270].copy()
        for name, matrix, color in [('before',H,(0,150,255)), ('after',candidate,(255,225,0))]:
            if matrix is None:
                continue
            arc = circle(matrix,length,width,radius)
            if arc is None:
                continue
            row[name] = distances(points,arc).tolist()
            line = (arc+.5)*[960/w,540/h]-[.5,120.5]
            cv2.polylines(panel,[np.rint(line).astype(np.int32)],True,color,1,cv2.LINE_AA)
        for xy in marks:
            cv2.circle(panel,tuple(xy),4,(255,255,255),1,cv2.LINE_AA)
        cv2.putText(panel,str(f),(10,22),0,.6,(255,255,255),2)
        panels.append(panel)
    cap.release()
    paired = [r for r in rows if r['before'] and r['after']]
    for r in paired:
        print(r['frame'],*[round(np.median(r[k]),2) for k in ('before','after')])
    for k in ('before','after'):
        if paired:
            print(k,np.percentile([r[k] for r in paired],[50,95]))
    p.out.mkdir()
    (p.out/'errors.json').write_text(json.dumps(rows,indent=2,allow_nan=False))
    if panels and not cv2.imwrite(str(p.out/'arcs.png'),np.vstack(panels)):
        raise OSError(p.out)


if __name__ == '__main__':
    main()
