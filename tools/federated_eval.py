"""Evaluación federada (experimental): cada club prueba los modelos en SU Mac, con SUS puntos marcados a mano, y
solo envía números. Así se decide qué modelo entra en Pizarra con pruebas de cientos de partidos reales, sin que nadie
reciba una sola imagen.

Examen: los fotogramas en que el entrenador marcó puntos del campo en «Calibrar» (ficha del partido, calibration.
anchors). Para cada modelo de puntos del campo (el actual y los candidatos de models/candidatos/), se calcula la
calibración de ese fotograma y el error en metros sobre cada punto marcado (un punto con nombre: distancia al sitio
real; un punto sobre una línea: distancia a esa línea). También se mide la calibración final de Pizarra
(homs_final) en esos fotogramas. Resultado: por modelo, fotogramas evaluados, error mediano y parte de fotogramas con
error < 1, 2 y 5 m. Sin vídeo, imágenes, nombres ni identificadores de partido.

Uso: .venv/bin/python tools/federated_eval.py [--out archivo.json]
"""
from __future__ import annotations

import argparse
import json
import secrets
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def landmarks() -> tuple[dict, dict]:
    L = json.loads((ROOT / "web" / "assets" / "landmarks.json").read_text())
    pts = {p["id"]: (float(p["x"]), float(p["y"])) for p in L["points"]}
    lines = {l["id"]: (l["axis"], float(l["value"])) for l in L["lines"]}
    return pts, lines


def point_errors(H: np.ndarray, marks: list, pts: dict, lines: dict) -> list[float]:
    """Error en metros de cada punto marcado con la calibración H (imagen → campo)."""
    out = []
    for m in marks:
        q = H @ np.array([m["x"], m["y"], 1.0])
        if abs(q[2]) < 1e-9:
            continue
        x, y = q[0] / q[2], q[1] / q[2]
        pid = m["id"].split("#")[0]
        if pid in pts:
            out.append(float(np.hypot(x - pts[pid][0], y - pts[pid][1])))
        elif pid in lines:
            axis, val = lines[pid]
            out.append(float(abs((x if axis == "x" else y) - val)))
    return out


def models_to_test() -> list[tuple[str, object, dict]]:
    """[(nombre, modelo YOLO de puntos del campo, kwargs)]: el actual y los candidatos (models/candidatos/*)."""
    from ultralytics import YOLO
    from analytics.pipeline import COREML_DIR, PITCH_MODEL
    out = []
    cur = COREML_DIR / "pitch_640.mlpackage"
    if cur.exists():
        out.append(("actual · pitch_640 (Core ML)", YOLO(str(cur), task="pose"), dict(imgsz=640)))
    cand = ROOT / "models" / "candidatos"
    for p in sorted(cand.glob("*")) if cand.exists() else []:
        if p.suffix in (".mlpackage", ".pt"):
            size = 1280 if "1280" in p.name else 640
            out.append((f"candidato · {p.stem}", YOLO(str(p), task="pose"), dict(imgsz=size)))
    # candidato de serie: el mismo modelo a más resolución (si están los pesos originales)
    if PITCH_MODEL.exists() and not any("1280" in n for n, _, _ in out):
        out.append(("candidato · pitch a 1280 px", YOLO(str(PITCH_MODEL)), dict(imgsz=1280)))
    return out


def run() -> dict:
    import supervision as sv
    from analytics.pipeline import PitchHomography
    from analytics.profile import from_profile
    pts, lines = landmarks()
    matches = json.loads((ROOT / "web" / "data" / "matches.json").read_text())
    exams = []                                               # (partido, fotograma, marcas, pitch, vídeo, homs_final)
    for m in matches:
        anchors = (m.get("calibration") or {}).get("anchors") or []
        meta_p = ROOT / "output" / m["id"] / "meta.json"
        if not anchors or not meta_p.exists():
            continue
        meta = json.loads(meta_p.read_text())
        video = meta.get("video_path") or f"uploads/{m['id']}.mp4"
        hf = ROOT / "output" / m["id"] / "homs_final.npz"
        Hs = {}
        if hf.exists():
            z = np.load(hf); Hs = {int(f): h for f, h in zip(z["frames"], z["H"])}
        for a in anchors:
            marks = [p for p in a.get("points", []) if p["id"].split("#")[0] in pts or p["id"].split("#")[0] in lines]
            if len(marks) >= 2:
                exams.append((m["id"], int(a["frame"]), marks, from_profile(m.get("profile")), video, Hs))
    res = {}
    models = models_to_test()
    variants = [(n, m_, kw_, False) for n, m_, kw_ in models]
    if models:                                              # el actual con la corrección del círculo (experimental)
        variants.append((models[0][0] + " + corrección del círculo", models[0][1], models[0][2], True))
    for name, model, kw, fix in variants:
        errs, frames, fails = [], 0, 0
        for mid, f, marks, pitch, video, _ in exams:
            cap = cv2.VideoCapture(str(ROOT / video) if not Path(video).is_absolute() else video)
            cap.set(cv2.CAP_PROP_POS_FRAMES, f); ok, img = cap.read(); cap.release()
            if not ok:
                continue
            kp = sv.KeyPoints.from_ultralytics(model(img, verbose=False, **kw)[0])
            hom = PitchHomography(0.5, pitch=pitch)
            H = None
            if len(kp.xy):
                conf = kp.confidence[0] if kp.confidence is not None else np.ones(len(kp.xy[0]))
                kxy = kp.xy[0]          # puntos vistos en la imagen (no confundir con pts, los del campo)
                if fix:
                    from analytics.circlefix import drop_border, refine
                    conf = drop_border(kxy, conf, (img.shape[1], img.shape[0])); kxy = refine(img, kxy, conf)
                H = hom._estimate(kxy, conf, (img.shape[1], img.shape[0]))
            frames += 1
            if H is None:
                fails += 1; continue
            e = point_errors(np.asarray(H, float), marks, pts, lines)
            if e:
                errs.append(float(np.median(e)))
        res[name] = summarize(errs, frames, fails)
    # la calibración final de Pizarra (todo el proceso: estabilizada, filtrada) en los mismos fotogramas
    errs, frames, fails = [], 0, 0
    for mid, f, marks, pitch, video, Hs in exams:
        frames += 1
        fr = np.array(sorted(Hs)) if Hs else np.array([])
        if not len(fr) or np.min(np.abs(fr - f)) > 2:
            fails += 1; continue
        H = Hs[int(fr[np.argmin(np.abs(fr - f))])]
        e = point_errors(np.asarray(H, float), marks, pts, lines)
        if e:
            errs.append(float(np.median(e)))
    res["Pizarra completa (calibración final)"] = summarize(errs, frames, fails)
    return dict(kind="federated_eval", report_version=1, report_id=secrets.token_hex(6), created=time.strftime("%Y-%m"),
                exam=dict(frames=len(exams), matches=len({e[0] for e in exams})), results=res)


def summarize(errs: list[float], frames: int, fails: int) -> dict:
    a = np.array(errs) if errs else np.array([np.inf])
    n = max(1, frames)
    return dict(frames=frames, no_calibration=fails,
                median_error_m=round(float(np.median(a)), 2) if errs else None,
                under_1m=round(float((a < 1).sum()) / n, 3), under_2m=round(float((a < 2).sum()) / n, 3),
                under_5m=round(float((a < 5).sum()) / n, 3))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    r = run()
    txt = json.dumps(r, ensure_ascii=False, indent=1)
    (a.out.write_text(txt) if a.out else print(txt))
