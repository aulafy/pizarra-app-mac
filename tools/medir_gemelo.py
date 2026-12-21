"""Evalúa la calibración a los pies de los jugadores del gemelo, sin emparejar IDs."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation


def proyectar(pose, xy, w, h):
    # Mundo Three.js (largo, altura, ancho). El contrato serializa (largo, ancho, altura).
    camera = np.array(pose["pos"])[[0,2,1]]
    world = np.column_stack((xy[:,0], np.zeros(len(xy)), xy[:,1]))
    coords = Rotation.from_quat(pose["quat_threejs"]).apply(world-camera, inverse=True)
    focal = h/(2*np.tan(np.deg2rad(pose["fov_v"])/2))
    uv = coords[:,:2] * [focal,-focal] / -coords[:,2:] + [w/2,h/2]
    ok = (coords[:,2]<-1) & (uv>=0).all(axis=1) & (uv<[w,h]).all(axis=1)
    return uv[ok],xy[ok]


def errores(pairs, matrices, centro, signs):
    result = []
    for frame, (uv, xy) in pairs.items():
        if frame not in matrices:
            continue
        q = np.c_[uv,np.ones(len(uv))] @ matrices[frame].T
        with np.errstate(divide="ignore", invalid="ignore"):
            diff = (q[:,:2]/q[:,2:] - centro)*signs - xy
        result.extend(np.linalg.norm(diff,axis=1))
    return np.nan_to_num(result,nan=np.inf)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base",type=Path)
    args = parser.parse_args()
    truth = json.loads((args.base/"uploads/gemelo/verdad.json").read_text())
    centro = np.array([truth["campo"]["largo"], truth["campo"]["ancho"]])/2
    variants = {}
    for suffix in ("","_v5","_verdad"):
        folder = args.base/"output"/("gemelo_juego60s"+suffix)
        meta = json.loads((folder/"meta.json").read_text())
        if meta["frames"]!=len(truth["frames"]) or not np.allclose(meta["pitch_m"],2*centro):
            raise ValueError(folder)
        with np.load(folder/"homs_final.npz") as z:
            variants[folder.name] = dict(zip(z["frames"],z["H"]))
    pairs = {}
    for i, frame in enumerate(truth["frames"]):
        if frame["cuadro"]!=i or abs(frame["t"]-truth["frames"][0]["t"]-i/meta["fps"])>.01:
            raise ValueError("Desfase en el gemelo")
        xy = np.array([[p["x"],p["y"]] for p in frame["agentes"] if p["visible"]]).reshape(-1,2)
        pairs[i] = proyectar(frame["camera_pose"],xy,meta["width"],meta["height"])
    common = {f:v for f,v in pairs.items() if all(f in m for m in variants.values())}
    print("Fotogramas comunes",len(common),"de",len(pairs))
    for label, matrices in variants.items():
        # Una sola convención de ejes por vídeo. No elegir la mejor por fotograma.
        signs = min([(1,1),(1,-1),(-1,1),(-1,-1)],
                    key=lambda s:np.median(errores(common,matrices,centro,s)))
        e = errores(common,matrices,centro,signs)
        print(label, "ejes", signs, "n",len(e),"p50/p90 (m)",np.round(np.percentile(e,[50,90]),3),
              "≤1m (%)",round(100*np.mean(e<=1),1))


if __name__=="__main__":
    main()
