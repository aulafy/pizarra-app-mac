"""¿Cambian posesión y pases con el temblor de una cámara baja? Referencia: el mismo cálculo con las posiciones sin temblor.
  .venv/bin/python research/suavizado/posesion.py <tracking.jsonl> <match.json> [minutos]"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parent)]
from analytics import metrics as M  # noqa: E402
from medir import CAM, FPS, observa  # noqa: E402

J = json.loads(Path(sys.argv[2]).read_text())
local = J["home_team"]["id"]
eq = {p["id"]: ("A" if p["team_id"] == local else "B") for p in J["players"]}
mins = float(sys.argv[3]) if len(sys.argv) > 3 else 10
P, B = {}, []
for linea in open(sys.argv[1]):
    d = json.loads(linea)
    if d["period"] != 1 or not d["player_data"]:
        continue
    f = d["frame"]
    if B and f - B[0][0] > mins * 600:
        break
    b = d["ball_data"]
    B.append((f, *((b["x"] + 52.5, b["y"] + 34) if b["x"] is not None else (np.nan, np.nan))))
    for p in d["player_data"]:
        P.setdefault(p["player_id"], []).append((f, p["x"] + 52.5, p["y"] + 34))
f0, n = B[0][0], (B[-1][0] - B[0][0]) * 3 + 1


def a30(q):
    q = np.array(q, float)
    F = (np.arange(int(q[0, 0]), int(q[-1, 0]) + 1) - f0) * 3
    fr = np.arange(F[0], F[-1] + 1)
    return fr, np.stack([np.interp(fr, (q[:, 0] - f0) * 3, q[:, c]) for c in (1, 2)], 1)


def corre(modo, lento, semilla=0):
    rg, T = np.random.default_rng(semilla), []
    for pid, q in P.items():
        fr, X = a30(q)
        if len(fr) < 60 or pid not in eq:
            continue
        g = pd.DataFrame(dict(frame=fr, x=X[:, 0], y=X[:, 1]))
        if modo != "verdad":
            O, cov, _, _ = observa(X, rg, lento=lento)
            g["x"], g["y"] = O.T
            if modo == "después":
                g["cxx"], g["cyy"], g["cxy"] = cov.T
            g = g[g.x.notna()]
        T.append(M.smooth_track(g, FPS, 1 if modo == "verdad" else 2).assign(label=str(pid), role="player", team_label=eq[pid], track_id=pid))
    fr, X = a30([b for b in B if np.isfinite(b[1])])
    if modo != "verdad":                                     # el balón: solo temblor blanco, 1 de cada 2
        X, _, _, _ = observa(X, np.random.default_rng(9), lento=.5, tapado=0)
    b = pd.DataFrame(dict(frame=fr, x=X[:, 0], y=X[:, 1], x_px=1., y_px=1.)).dropna()
    pos, ev = M.possession(pd.concat(T), M.ball_track(b, n), FPS)
    return pos, ev


if __name__ == "__main__":
    V, EV = corre("verdad", 0)
    print("verdad: pases y pérdidas", EV.type.value_counts().to_dict(), "asignada", round(V.team.notna().mean(), 2))
    for lento in (1., 2., 3.):
        for modo in ("antes", "después"):
            r = []
            for s in range(3):
                p, e = corre(modo, lento, s)
                k = p.team.notna() & V.team.notna()
                bien = 0
                for t in ("pass", "turnover"):
                    a, libres = EV[EV.type == t], list(e[e.type == t].frame)
                    for f, x, y in zip(a.frame, a.from_label, a.to_label):
                        c = [g for g in libres if abs(g - f) < 30]
                        if c:
                            libres.remove(min(c, key=lambda g: abs(g - f)))
                            bien += 1
                r.append(((p.team == V.team)[k].mean(), p.team.notna().mean(), (p.possessor == V.possessor)[k].mean(), len(e), bien / max(1, len(e)), bien / max(1, len(EV))))
            r = np.mean(r, 0)
            print(f"temblor {lento} px {modo:8s} equipo bien {r[0]:.0%} · jugador bien {r[2]:.0%} · asignada {r[1]:.0%} · sucesos {r[3]:.0f}: ciertos {r[4]:.0%}, encontrados {r[5]:.0%}", flush=True)
