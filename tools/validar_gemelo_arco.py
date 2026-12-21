"""C04. Error de geometría en metros con la cámara del gemelo, orientación fija."""
import argparse
import json
from pathlib import Path
import sys
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analytics.arcfit import fit_arc, physical_arc, supported_field
from analytics.midline import foreground_stripe


def project(pose, points, w, h):
    origin = np.asarray(pose['pos'])[[0,2,1]]
    world = np.column_stack((points[:,0], np.zeros(len(points)), points[:,1]))
    local = (world-origin) @ Rotation.from_quat(pose['quat_threejs']).as_matrix()
    f = h/2/np.tan(np.radians(pose['fov_v']/2))
    xy = [w/2,h/2] + local[:,:2]*[f,-f]/np.maximum(-local[:,2:],1e-8)
    visible = (local[:,2] < -1) & (xy >= 0).all(axis=1) & (xy < [w,h]).all(axis=1)
    return xy, visible


def errors(H, pixels, points, center):
    q = np.column_stack((pixels, np.ones(len(points)))) @ H.T
    if np.any(np.abs(q[:,2]) < 1e-10):
        raise ValueError('Proyección al infinito')
    return np.linalg.norm(q[:,:2]/q[:,2:]-center-points,axis=1)


def metrics(values):
    if not values:
        return None
    return dict(n=len(values), p50=float(np.median(values)),p95=float(np.percentile(values,95)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['folder','homographies','report']:
        parser.add_argument(name,type=Path)
    parser.add_argument("--band", action="store_true")
    parser.add_argument("--physical", action="store_true")
    parser.add_argument("--guard", action="store_true")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument('--step', type=int, default=25)
    p = parser.parse_args()
    truth = json.loads((p.folder/'verdad.json').read_text())
    cap = cv2.VideoCapture(str(p.folder/'juego60s.mp4'))
    w,h = int(cap.get(3)),int(cap.get(4))
    if cap.get(7) != len(truth['frames']) or not 0 <= p.offset < p.step or p.offset >= len(truth["frames"]):
        parser.error('Vídeo no sincronizado o intervalo inválido')
    length,width = truth['campo']['largo'],truth['campo']['ancho']
    center = np.array([length/2,width/2])
    z = np.load(p.homographies)
    homs = dict(zip(z['frames'],z['H']))
    grid = np.array(np.meshgrid(np.linspace(-length/2,length/2,31),
                                np.linspace(-width/2,width/2,21))).reshape(2,-1).T
    groups = {name:[[],[]] for name in ['grid','outer','players','paired_grid','paired_outer','paired_players']}
    standalone = {key:[] for key in ("grid","outer","players")}
    rows = []
    for frame in truth['frames'][p.offset::p.step]:
        i = frame['cuadro']
        H = homs.get(i)
        row = dict(frame=i,baseline=H is not None,fit=False)
        rows.append(row)
        if H is None and not p.band:
            continue
        if int(cap.get(1)) != i:
            cap.set(1,i)
        ok, image = cap.read()
        if not ok:
            raise OSError(i)
        stripe = foreground_stripe(image)
        if p.band:
            from analytics.bandcal import estimate
            candidate = estimate(image,stripe,length,width,9.15)
        else:
            candidate = fit_arc(image,stripe,H,length,width,9.15)
        if p.physical:
            candidate = physical_arc(candidate,(w,h),length,width,9.15)
        if p.guard and not supported_field(image,candidate,length,width,9.15):
            candidate = None
        row.update(stripe=stripe is not None,fit=candidate is not None)
        if candidate is None and H is None:
            continue
        players = np.array([[a['x'],a['y']] for a in frame['agentes'] if a['visible']]).reshape(-1,2)
        for group,points in [('grid',grid),('players',players)]:
            pix, vis = project(frame['camera_pose'],points,w,h)
            before = errors(H,pix[vis],points[vis],center) if H is not None else None
            after = before if candidate is None else errors(candidate,pix[vis],points[vis],center)
            masks = {group:np.ones(len(after),bool)}
            if group=='grid':
                masks['outer'] = np.linalg.norm(points[vis],axis=1)>15
            for key,mask in masks.items():
                if candidate is not None:
                    standalone[key].extend(after[mask].tolist())
                if before is None:
                    row[key] = [None,metrics(after[mask].tolist())]
                    continue
                row[key]=[metrics(before[mask].tolist()),metrics(after[mask].tolist())]
                for prefix in (['','paired_'] if candidate is not None else ['']):
                    for bucket,arr in zip(groups[prefix+key],(before,after)):
                        bucket.extend(arr[mask].tolist())
    cap.release()
    summary = {k:list(map(metrics,v)) for k,v in groups.items()}
    summary.update(sampled=len(rows),baseline=sum(r['baseline'] for r in rows),fit=sum(r['fit'] for r in rows))
    summary["standalone"] = {k:metrics(v) for k,v in standalone.items()}
    with p.report.open('x') as out:
        json.dump(dict(summary=summary,rows=rows),out,indent=2,allow_nan=False)
    print(summary)


if __name__ == '__main__':
    main()
