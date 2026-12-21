"""Detecta saltos breves de ida y vuelta sin reconstruir el tramo dudoso."""
from math import dist


def suspect_frames(ball, fps, valid_frames=None):
    points = ball.loc[ball.detected, ["frame","x","y","x_px","y_px"]].dropna()
    obs = list(points.itertuples(index=False, name=None))
    jumps = []
    for i, (a,b) in enumerate(zip(obs, obs[1:])):
        dt = (b[0]-a[0])/fps
        if (0 < dt <= .15 and dist(a[1:3],b[1:3]) > 5+35*dt
                and dist(a[3:],b[3:]) > 80):
            jumps.append(i)
    invalid = set()
    for i,j in zip(jumps,jumps[1:]):
        if i < 1 or j+2 >= len(obs):
            continue
        a,b = obs[i],obs[j+1]
        if (b[0]-a[0] > .4*fps or dist(a[1:3],b[1:3]) > 3
                or dist(a[3:],b[3:]) > 60):
            continue
        # Exigir continuidad a ambos lados y no atravesar cortes de calibración.
        if any(q[0]-p[0] > .15*fps or dist(p[1:3],q[1:3]) > 3
               for p,q in ((obs[i-1],a),(b,obs[j+2]))):
            continue
        if valid_frames is not None and not all(f in valid_frames for f in range(a[0],b[0]+1)):
            continue
        invalid.update(range(a[0]+1,b[0]))
    return invalid


def mask_jumps(ball, fps, valid_frames=None):
    invalid = suspect_frames(ball, fps, valid_frames)
    mask = ball.frame.isin(invalid)
    ball.loc[mask, ["x","y","x_px","y_px"]] = float("nan")
    ball.loc[mask,"detected"] = False
    return invalid
