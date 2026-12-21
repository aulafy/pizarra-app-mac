"""Barrido de analytics.seguidor.SeguidorApariencia (ByteTrack + apariencia + IoU con margen) sobre las detecciones y
rasgos guardados (tests/barrido_seguimiento.py detectar, tests/rastreo_apariencia.py rasgos). lam=0 y expand=0 es
ByteTrack igual que el del análisis.
Uso: python tests/barrido_bytea.py 132877 [--rejilla lam=0,0.5,1 expand=0,0.3 min_sim=0.3,0.5 rescate=0.8,0.9 buffer=30,90]
"""
import argparse, itertools, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests"))
from barrido_seguimiento import D, examen  # noqa: E402

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("clip"); ap.add_argument("--rasgos", default="rasgos")
    ap.add_argument("--rejilla", nargs="*", default=["lam=0,0.5,1", "expand=0,0.3", "min_sim=0.3,0.5", "rescate=0.85", "buffer=30,90"])
    a = ap.parse_args()
    import supervision as sv
    from analytics.seguidor import SeguidorApariencia
    z = np.load(ROOT / "output" / f"{a.clip}_det.npz"); d = z["d"]; paso = int(z["paso"]); fps = float(z["fps"])
    A = np.load(ROOT / "output" / f"{a.clip}_{a.rasgos}.npy")
    g0 = np.loadtxt(D / f"{a.clip}.txt", delimiter=",", usecols=range(6))
    g = {int(f): np.c_[g0[g0[:, 0] == f][:, 1], g0[g0[:, 0] == f][:, 2:4], g0[g0[:, 0] == f][:, 2:4] + g0[g0[:, 0] == f][:, 4:6]]
         for f in np.unique(g0[:, 0]) if f <= d[:, 0].max()}
    por_f = defaultdict(list)
    for i, r in enumerate(d): por_f[int(r[0])].append(i)
    rej = {k: v.split(",") for k, v in (x.split("=") for x in a.rejilla)}; res = []
    for vals in itertools.product(*rej.values()):
        p = dict(zip(rej, vals))
        tr = SeguidorApariencia(frame_rate=max(1, round(fps / paso)), lost_track_buffer=int(p.get("buffer", 30)),
                                minimum_matching_threshold=0.9, minimum_consecutive_frames=3, expand=float(p["expand"]),
                                lam=float(p["lam"]), min_sim=float(p["min_sim"]), sim_rescate=float(p["rescate"]))
        F, B, T = [], [], []
        for f in range(0, int(d[:, 0].max()) + 1, paso):
            ii = np.array(por_f.get(f, []), int)
            det = sv.Detections(xyxy=d[ii, 1:5].reshape(-1, 4), confidence=d[ii, 5], class_id=d[ii, 6].astype(int),
                                data={"k": ii})
            out = tr.update_with_detections(det, A[ii] if float(p["lam"]) else None)
            F.append(f); B.append(d[out.data["k"], 1:5] if len(out) else np.zeros((0, 4)))
            T.append(out.tracker_id if len(out) else np.zeros(0))
        r = dict(**p, **examen(g, F, B, T)); res.append(r); print(json.dumps(r), flush=True)
    (ROOT / "output" / f"{a.clip}_bytea_{a.rasgos}.json").write_text(json.dumps(res, indent=1))

if __name__ == "__main__":
    main()
