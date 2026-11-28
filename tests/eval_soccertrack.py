"""Error real frente a GPS en SoccerTrack (cámara fija, vista gran angular 6500x1000, GNSS a 10 Hz, 0,22 m de error propio).
Pie de cada jugador = centro inferior de su caja anotada -> campo con la calibración -> distancia a su GPS (en metros del campo).
Uso: .venv/bin/python tests/eval_soccertrack.py
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analytics import panocal as PC  # noqa: E402
from analytics import fixedcal as FC  # noqa: E402

D = ROOT / "descargas" / "soccertrack"
W, H = 6500, 1000


def load_kp():
    kp = json.load(open(D / "fisheye_keypoints.json"))
    return np.array([[*v, *eval(k)] for k, v in kp.items()], float)


def gnss_to_field():
    g = json.load(open(D / "gnss_keypoints.json"))
    F = np.array([eval(k) for k in g], float); L = np.array(list(g.values()), float)      # (lon, lat)
    Hm, _ = cv2.findHomography(L, F, 0)
    r = cv2.perspectiveTransform(L.reshape(-1, 1, 2), Hm).reshape(-1, 2) - F
    return Hm, float(np.sqrt(np.mean(np.sum(r ** 2, 1))))


def load_seg(name):
    a = pd.read_csv(D / "wide_view" / "annotations" / f"F_{name}.csv", header=[0, 1, 2], index_col=0)
    g = pd.read_csv(D / "GNSS" / f"G_{name}.csv", header=[0, 1, 2], index_col=0)
    return a, g


def pairs(a, g, Hg, fps=25, hz=10, step=5):
    """(pie_px, campo_GPS) para cada jugador visible, cada `step` fotogramas."""
    rows = []
    for fr in a.index[::step]:
        gi = int(round((fr - 1) * hz / fps))
        if gi >= len(g):
            break
        for (team, pid) in {(t, p) for t, p, _ in a.columns if t != "BALL"}:
            try:
                left, top, w, h = (a.loc[fr, (team, pid, k)] for k in ("bb_left", "bb_top", "bb_width", "bb_height"))
                lat, lon = g.iloc[gi][(team, pid, "Lat")], g.iloc[gi][(team, pid, "Lon")]
            except KeyError:
                continue
            if any(pd.isna(v) for v in (left, top, w, h, lat, lon)):
                continue
            foot = (left + w / 2, top + h)
            field = cv2.perspectiveTransform(np.array([[[lon, lat]]], float), Hg).reshape(2)
            rows.append((*foot, *field, fr, f"{team}-{pid}"))
    return pd.DataFrame(rows, columns=["u", "v", "X", "Y", "frame", "player"])


def err_m(model, P):
    est = model.image_to_field(P[["u", "v"]].to_numpy(float))
    return np.linalg.norm(est - P[["X", "Y"]].to_numpy(float), axis=1)


USER_PTS = [(52.5, 34.0), (52.5, 0.0), (52.5, 68.0), (16.5, 13.84), (16.5, 54.16), (88.5, 13.84), (88.5, 54.16), (0.0, 68.0), (105.0, 68.0)]

if __name__ == "__main__":
    kp = load_kp()
    Hg, rms_g = gnss_to_field()
    print(f"GPS -> campo: residuo de la conversión {rms_g:.2f} m (con los 65 puntos GNSS del dataset)")
    P = pd.concat([pairs(*load_seg(n), Hg) for n in ("20200220_1_0000_0030", "20200220_1_0030_0060")], ignore_index=True)
    print(f"{len(P)} pares jugador-fotograma ({P.player.nunique()} jugadores)")

    rng = np.random.default_rng(0)
    ref = PC.fit_planar(kp, W, H, radial=True)
    # usuario: 9 puntos "marcables" (el clic real de la referencia + 4 px de error)
    sel = np.array([k for k in kp if tuple(k[2:]) in USER_PTS])
    user_clicks = sel.copy(); user_clicks[:, :2] += rng.normal(0, 4.0, (len(sel), 2))
    user = PC.fit_planar(user_clicks, W, H, radial=True)
    held = np.array([k for k in kp if tuple(k[2:]) not in USER_PTS])

    def report(name, m):
        e = err_m(m, P)
        eh = np.linalg.norm(m.image_to_field(held[:, :2]) - held[:, 2:], axis=1)
        print(f"{name:<32} jugadores vs GPS: mediana {np.median(e):.2f} m · p90 {np.percentile(e, 90):.2f} m · "
              f"p95 {np.percentile(e, 95):.2f} m | puntos de control no usados: media {eh.mean():.2f} m")
        return e

    report("Referencia (65 puntos)", ref)
    report("Usuario (9 clics, 4 px de error)", user)

    # afinado con líneas: fondo mediano de la cámara fija -> píxeles de línea -> puntos sobre línea asignados
    bg = FC.background(str(D / "wide_view" / "videos" / "F_20200220_1_0000_0030.mp4"), n=40)
    cv2.imwrite("/private/tmp/claude-501/-Users-a--claude/4bdd15a1-fb36-43d4-9656-ae4b481b77d2/scratchpad/st_bg.jpg", bg)
    px = FC.line_pixels(bg, max_pts=6000)
    print(f"píxeles de línea en el fondo: {len(px)}")
    from scipy.spatial import cKDTree
    m = user
    for r in (25, 15, 10, 6, 4, 3):
        best = np.full(len(px), np.inf); bk = np.full(len(px), -1)
        for k, Pseg in FC._segment_samples(0.1):
            q = m.field_to_image(Pseg)
            ok = (q[:, 0] > -20) & (q[:, 0] < W + 20) & (q[:, 1] > -20) & (q[:, 1] < H + 20)
            if ok.sum() < 2:
                continue
            d, _ = cKDTree(q[ok]).query(px, distance_upper_bound=r)
            b = d < best; best[b] = d[b]; bk[b] = k
        rows = []
        for k in np.unique(bk[bk >= 0]):
            s = px[bk == k]
            if len(s) < 15:
                continue
            ax, val, _, _ = FC.SEGMENTS[k]
            for u, v in s[:: max(1, len(s) // 120)]:
                rows.append([u, v, val, np.nan] if ax == "x" else [u, v, np.nan, val])
        m = PC.fit_planar(np.vstack([user_clicks, np.array(rows)]), W, H, radial=True, H0=m.H)
    print(f"  ({len(rows)} puntos de línea en la última iteración)")
    report("Usuario + líneas automáticas", m)
    json.dump(dict(ref=ref.to_dict(), user=user.to_dict(), refined=m.to_dict()),
              open("/private/tmp/claude-501/-Users-a--claude/4bdd15a1-fb36-43d4-9656-ae4b481b77d2/scratchpad/st_models.json", "w"))
