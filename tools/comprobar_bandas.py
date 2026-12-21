"""C05. Validar la banda opuesta a partir del círculo y la banda próxima."""
import argparse
import json
from pathlib import Path
import sys
import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from analytics.bandcal import estimate, near_band
from analytics.midline import foreground_stripe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['video','marks','output']:
        parser.add_argument(name,type=Path)
    parser.add_argument("--distributed", action="store_true")
    p = parser.parse_args()
    cap = cv2.VideoCapture(str(p.video))
    rows,panels = [],[]
    for key,point in json.loads(p.marks.read_text()).items():
        cap.set(1,int(key))
        ok, image = cap.read()
        if not ok:
            raise OSError(key)
        h,w = image.shape[:2]
        stripe = foreground_stripe(image,max_drift=225)
        H = estimate(image,stripe,105,68,9.15,near=True, distributed=p.distributed)
        row = dict(frame=int(key),estimated=H is not None)
        rows.append(row)
        panel = cv2.resize(image,(960,540),interpolation=cv2.INTER_AREA)
        if H is not None:
            S = np.array([[960/w,0,480/w-.5],[0,540/h,270/h-.5],[0,0,1]])
            B = S @ np.linalg.inv(H)
            t = np.linspace(0,2*np.pi,361)
            # Medir el tramo visible además del cruce opuesto.
            m,b = near_band(panel)
            line = np.array([0.,1.,-68.]) @ np.linalg.inv(B)
            xcheck = np.arange(960)
            ycheck = m*xcheck+b
            visible = (ycheck>=390)&(ycheck<532)
            residual = abs(line[0]*xcheck+line[1]*ycheck+line[2])/np.hypot(*line[:2])
            row["near_discrepancy_960"] = float(np.median(residual[visible]))
            for x,y,color in [([0,105],[0,0],(255,230,0)),([0,105],[68,68],(0,180,255)),
                              ([52.5]*2,[0,68],(0,180,255)),
                              (52.5+9.15*np.cos(t),34+9.15*np.sin(t),(0,180,255))]:
                pix = B @ np.array([x,y,np.ones(len(x))])
                # Recortar segmentos que atraviesan el plano de cámara antes de dividir.
                if len(x)==2 and pix[2].min()<=0:
                    i = pix[2].argmin()
                    if pix[2,1-i]<=0:
                        continue
                    alpha = (1e-4-pix[2,i])/(pix[2,1-i]-pix[2,i])
                    pix[:,i] += alpha*(pix[:,1-i]-pix[:,i])
                xy = np.rint(pix[:2]/pix[2]).T.astype(np.int32)
                cv2.polylines(panel,[xy],False,color,2,cv2.LINE_AA)
            if point:
                cross = B @ [52.5,0,1]
                row['error_px'] = float(np.linalg.norm((cross[:2]/cross[2]-point)*[w/960,h/540]))
                cv2.circle(panel,tuple(point),6,(0,0,255),2)
        cv2.putText(panel,key,(10,35),0,.8,(0,0,0),2)
        panels.append(panel)
    cap.release()
    p.output.mkdir()
    (p.output/'report.json').write_text(json.dumps(rows,indent=2,allow_nan=False))
    if not cv2.imwrite(str(p.output/'review.jpg'),np.vstack(panels)):
        raise OSError(p.output)
    print(rows)


if __name__ == '__main__':
    main()
