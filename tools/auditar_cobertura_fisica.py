"""Contrasta la cobertura de una ficha con tracks.csv y la calibración del mismo análisis."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analytics.stabilize import drift, slipping_frames


def audit(folder, spans):
    meta = json.loads((folder / "meta.json").read_text())
    fps = meta["fps"]
    with np.load(folder / "homs_final.npz") as h:
        hs = dict(zip(h["frames"], h["H"]))
    with np.load(folder / "camera_flow.npz") as flow:
        dr = drift(hs, flow, meta)
    bad = slipping_frames(dr) & set(hs) if not meta.get("fixed_camera") else set()
    steady = set(hs) - bad
    data = pd.read_csv(folder / "tracks.csv")
    counts = Counter()
    edge = round(.4 * fps)
    last = -1
    for tid, start, end in sorted(spans, key=lambda span: span[1]):
        if start <= last or end <= start or end >= meta["frames"]:
            raise ValueError("Intervalos solapados o fuera de rango")
        last = end
        t = data[data.track_id == tid].drop_duplicates("frame").set_index("frame")
        if t.empty:
            raise ValueError(f"Pista desconocida {tid}")
        positions = set(t[t.x.notna() & t.y.notna()].index)
        estimated = set(t[t.estimated].index)
        speeds = set(t[t.speed_kmh.ge(0)].index)
        for f in range(start + 1, end + 1):
            pair = {f - 1, f}
            if not pair <= positions:
                cause = "sin_posicion"
            elif pair & estimated:
                cause = "estimado"
            elif pair <= speeds:
                cause = "medido"
            elif pair & bad:
                cause = "deriva"
            elif not set(range(f - 1 - edge, f + edge + 1)) <= steady:
                cause = "cerca_de_corte"
            else:
                cause = "otros_sin_velocidad"
            counts[cause] += 1
    return dict(intervalos=counts, segundos={k: round(v/fps, 3) for k,v in counts.items()},
                pares_camara=len(dr), fotogramas_con_deriva=len(bad))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--tramo", nargs=3, type=int, action="append", required=True,
                        metavar=("TRACK_ID", "INICIO", "FIN"))
    args = parser.parse_args()
    print(json.dumps(audit(args.folder, args.tramo), indent=2))
