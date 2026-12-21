"""Revisión visual de cortes entre tracks. Solo propone alias de presentación."""
from collections import defaultdict
from pathlib import Path
import numpy as np


def candidates(dets, fps):
    # La mediana de desplazamientos compartidos aproxima el paneo de cámara.
    by_frame = defaultdict(dict)
    groups = {}
    for key, rows in dets.sort_values("frame").groupby("track_id"):
        rows = list(rows.itertuples())
        for r in rows:
            by_frame[r.frame][key] = np.array([(r.x1+r.x2)/2, r.y2])
        if len(rows) >= 3:
            groups[key] = rows
    starts = sorted((rows[0].frame, k) for k, rows in groups.items())
    from bisect import bisect_right
    for i, rows in groups.items():
        a = rows[-1]
        left = bisect_right(starts, (a.frame, float("inf")))
        for n in range(left, len(starts)):
            f, j = starts[n]
            gap = (f-a.frame)/fps
            if gap > 5:
                break
            b = groups[j][0]
            if (a.team_label != b.team_label or a.role != b.role or
                    getattr(a, "segment", 0) != getattr(b, "segment", 0)):
                continue
            h, k = a.y2-a.y1, b.y2-b.y1
            if min(h,k) < max(35, .63*max(h,k)):
                continue
            u, v = by_frame[a.frame], by_frame[f]
            shifts = [v[p]-u[p] for p in u.keys() & v.keys() if p != i and p != j]
            pan = np.median(shifts, axis=0) if len(shifts)>=4 else 0
            error = float(np.linalg.norm(v[j]-u[i]-pan)/max(h,k))
            same = getattr(a,"track_id_raw",-1) >= 0 and a.track_id_raw == b.track_id_raw
            if error <= .5+min(2.5, 2*gap):
                yield dict(src=int(i), dst=int(j), frame=int(f), gap=gap, error=error,
                           same_raw=bool(same)), rows[-5:], groups[j][:5]


def select(scores):
    ranked = defaultdict(list)
    for c in scores:
        for side in ("src", "dst"):
            ranked[side,c[side]].append(c["cost"])
    return [c for c in scores if c["similarity"] >= (.73 if c["same_raw"] else .90)
            and c["cost"] < .29 and all(
                len(ranked[s,c[s]]) == 1 or sorted(ranked[s,c[s]])[1] > c["cost"]+.06
                for s in ("src","dst"))]


def review(dets, fps, video, weights):
    import cv2
    from .reid_red import Huella
    pairs = list(candidates(dets, fps))
    if not pairs or not Path(weights).is_file() or not Path(video).is_file():
        return [], []
    net = Huella(weights)
    requests = defaultdict(dict)
    for c, before, after in pairs:
        for r in before+after:
            if r.conf >= .35:
                requests[r.frame][r.track_id] = (r.x1,r.y1,r.x2,r.y2)
    features = {}
    cap = cv2.VideoCapture(str(video))
    cursor = 0
    try:
        for f, boxes in sorted(requests.items()):
            if f-cursor > fps:
                cap.set(1, f)
                cursor = f
            while cursor < f:
                cap.grab()
                cursor += 1
            ok, im = cap.read()
            cursor += 1
            if not ok:
                continue
            vecs = net(im, np.asarray(list(boxes.values())), np.ones(len(boxes)))
            for key, vec in zip(boxes, vecs):
                features[f,key] = vec
    finally:
        cap.release()
    scores = []
    for c, before, after in pairs:
        vectors = []
        for rows in (before,after):
            bank = [features[r.frame,r.track_id] for r in rows if (r.frame,r.track_id) in features]
            if len(bank) >= 2:
                vec = np.mean(bank,axis=0)
                vectors.append(vec/max(1e-8,np.linalg.norm(vec)))
        if len(vectors)==2:
            sim = float(vectors[0] @ vectors[1])
            scores.append(dict(c, similarity=sim, cost=1-sim+.12*c["error"]+.025*c["gap"]))
    return select(scores), scores


def visual_links(dets, tracks, fps, video, weights):
    """No propagar una hipótesis al siguiente track bruto ni tras una ausencia."""
    if not Path(weights).is_file() or not Path(video).is_file():
        return [], []
    labels = tracks[["track_id", "team_label", "role"]].drop_duplicates("track_id")
    labels = labels[labels.team_label.isin(["A","B"]) & labels.role.isin(["player","goalkeeper"])]
    data = dets.merge(labels, on="track_id").sort_values("frame")
    links, scores = review(data, fps, video, weights)
    groups = data.groupby("track_id")
    for link in links:
        rows = groups.get_group(link["dst"])
        last = link["frame"]
        raw = rows.iloc[0].get("track_id_raw")
        for r in rows.itertuples():
            if r.frame-last > .45*fps or getattr(r,"track_id_raw",None) != raw:
                break
            last = int(r.frame)
        link["end"] = last
    return links, scores
