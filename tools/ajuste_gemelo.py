"""Contrasta el prototipo local de cámara con los píxeles de los pies del gemelo."""
import argparse
import json
import sys
from pathlib import Path
import cv2
import numpy as np
from medir_gemelo import proyectar, errores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base",type=Path)
    args = parser.parse_args()
    sys.path.insert(0,str(args.base/"gemelo"))
    import camara
    video = args.base/"uploads/gemelo"
    truth = json.loads((video/"verdad.json").read_text())
    cap = cv2.VideoCapture(str(video/"juego60s.mp4"))
    for suffix in ("","_v5"):
        folder = args.base/"output"/("gemelo_juego60s"+suffix)
        profile = json.loads((folder/"meta.json").read_text())["profile"]
        center = np.array([profile["length"],profile["width"]])/2
        before, after, pairs = {}, {}, {}
        with np.load(folder/"homs_final.npz") as z:
            for i in np.linspace(0,len(z["frames"])-1,32,dtype=int):
                frame = int(z["frames"][i])
                cap.set(1,frame)
                ok,img = cap.read()
                if not ok or round(cap.get(1))!=frame+1:
                    raise IOError(frame)
                h,w = img.shape[:2]
                H = z["H"][i]
                before[frame] = after[frame] = H
                ref = truth["frames"][frame]
                assert ref["cuadro"]==frame
                xy = np.array([[p["x"],p["y"]] for p in ref["agentes"] if p["visible"]])
                pairs[frame] = proyectar(ref["camera_pose"],xy,w,h)
                pose = camara.pose(H,w,h,profile["width"])
                if pose is None:
                    continue
                f,R,t,mirror = pose
                (f,R,t),e0,e1 = camara.ajustar(img,f,R,t,profile)
                if e1[0] < e0[0] and e1[1] >= e0[1]:
                    K = np.array([[f,0,w/2],[0,f,h/2],[0,0,1]])
                    M = np.linalg.inv(K @ np.column_stack((R[:,:2],t)))
                    after[frame] = camara.MIRROR(profile["width"]) @ M if mirror else M
        print(folder.name, "cambios",sum(before[k] is not after[k] for k in before),flush=True)
        for matrices in (before,after):
            e = errores(pairs,matrices,center,(1,1))
            print(len(e),np.round(np.percentile(e,[50,90]),3),flush=True)
    cap.release()


if __name__=="__main__":
    main()
