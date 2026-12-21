"""Comprobaciones manuales de C18. El acierto de punto no mide la precisión de una máscara."""
import json
from pathlib import Path
import sys
import cv2
import numpy as np


def read(folder,key):
    return json.loads((folder/f'{key}.json').read_text())


def score(folder):
    results = {}
    for key,ref,scale,off in [('track','manual',2,100),('white','white_manual',1,110)]:
        manual = read(folder,ref)
        response = read(folder,key)
        assert response['samples']==list(range(0,300,15))
        points = {}
        for e in response['elements']:
            if e['type']!='video_tracks':
                continue
            for t,xy,identity in zip(e['timestamps'],e['points'],e['object_ids'],strict=True):
                frame = min(response['samples'],key=lambda f:abs(t-f*1001/30000))
                if abs(t-frame*1001/30000)<.1:
                    points.setdefault(frame,[]).append(dict(point=xy,id=identity))
        checks = {}
        for f,b in zip(manual['frames'],manual['boxes'],strict=True):
            box = np.array(b)*scale+[0,off,0,off]
            predictions = points.get(f,[])
            hit = False
            if len(predictions)==1:
                x,y = predictions[0]['point']
                hit = bool(box[0]<=x<=box[2] and box[1]<=y<=box[3])
            checks[f] = dict(box=box.tolist(),predictions=predictions,hit=hit)
        results[key]=checks
        print(key,'hits',sum(v['hit'] for v in checks.values()),'samples',len(checks),'predicted frames',len(points))
    for k,poly in read(folder,'manual')['polygons'].items():
        truth = np.zeros((504,896),np.uint8)
        cv2.fillPoly(truth,[np.int32(poly)+np.int32([0,100])],1)
        masks = [file for elem in read(folder,'seg'+k)['elements'] for file in elem.get('masks',[])]
        if len(masks)==1:
            mask = cv2.imread(str(folder/masks[0]),0)>0
            assert mask.shape==truth.shape
            results['seg'+k] = float((truth&mask).sum()/(truth|mask).sum())
        else:
            results['seg'+k] = None
        print('seg'+k,results['seg'+k])
    (folder/'scores.json').write_text(json.dumps(results,indent=2))


if __name__ == '__main__':
    score(Path(sys.argv[1]))
