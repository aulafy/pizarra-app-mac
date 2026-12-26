"""Recalibra el campo de un partido ya analizado siguiendo el movimiento de la cámara.

Reutiliza las detecciones de output/<clip>/detections.csv, ejecuta el modelo de líneas y el
flujo óptico del fondo, resuelve una homografía por frame (analytics/camera.py) y vuelve a
calcular métricas, momentos y datos web.

Uso: .venv/bin/python recalibrate.py <clip> --video uploads/<clip>.mp4 [--max-frames N]
"""
import argparse
import json
import logging
import shutil
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
from ultralytics import YOLO  # noqa: E402
from ultralytics.utils import LOGGER  # noqa: E402

from analytics import camera  # noqa: E402
from analytics.pipeline import PITCH_MODEL  # noqa: E402

LOGGER.setLevel(logging.ERROR)
ROOT = Path(__file__).parent

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("clip")
    p.add_argument("--video", required=True)
    p.add_argument("--device", default="mps")
    p.add_argument("--max-frames", type=int)
    p.add_argument("--reuse-camera", action="store_true", help="no repetir la pasada de cámara si ya existe")
    p.add_argument("--manual", action="store_true", help="usar los puntos marcados a mano (ficha del partido)")
    p.add_argument("--fixed", action="store_true",
                   help="cámara fija (trípode): una sola cámara con distorsión, clics + líneas blancas del fondo")
    a = p.parse_args()

    out = ROOT / "output" / a.clip
    meta = json.loads((out / "meta.json").read_text())
    dets = pd.read_csv(out / "detections.csv")
    npz = out / "camera.npz"
    n_frames = meta["frames"] if a.max_frames is None else min(meta["frames"], a.max_frames)

    manual = None
    if a.manual:
        from analytics.profile import from_profile, landmarks as _lm
        match = next(m for m in json.loads((ROOT / "web" / "data" / "matches.json").read_text()) if m["id"] == a.clip)
        ficha = match.get("profile") or {}
        pitch = from_profile(ficha)                      # las medidas de la ficha, no las calculadas en una calibración anterior
        lm = _lm(pitch)                                  # puntos con las medidas de ESTE campo (no siempre fútbol 11)
        landmarks = {p_["id"]: (p_["x"], p_["y"]) for p_ in lm["points"]}
        # Puntos sobre líneas conocidas: solo se conoce una coordenada (la otra, NaN).
        # En la ficha se guardan como "ln_banda_cerca#2" (varios clics en la misma línea).
        for ln in lm.get("lines", []):
            landmarks[ln["id"]] = (ln["value"], float("nan")) if ln["axis"] == "x" else (float("nan"), ln["value"])
        manual = {}
        for anc in (match.get("calibration") or {}).get("anchors", []):
            pts = [(p_["x"], p_["y"], *landmarks[p_["id"].split("#")[0]]) for p_ in anc["points"]
                   if p_.get("id", "").split("#")[0] in landmarks]
            if pts:
                manual[int(anc["frame"])] = pts
        n_eq = sum(sum(1 for c in p_[2:] if c == c) for v in manual.values() for p_ in v)
        if n_eq < 8:
            sys.exit("Hacen falta más puntos: al menos 4 puntos, o su equivalente con puntos sobre líneas.")
        print(f"Anclas manuales: {sorted(manual)}")

    if a.fixed:
        if not manual:
            sys.exit("El modo de cámara fija necesita los puntos marcados (--manual) en la ficha del partido.")
        from analytics import fixedcal
        clicks = np.array([p_ for pts in manual.values() for p_ in pts], float)   # cámara fija: todos valen
        bg = fixedcal.background(a.video, n=60, max_frames=n_frames)
        px = fixedcal.line_pixels(bg)
        from analytics.profile import from_meta
        fixedcal.use_pitch(from_meta(meta))            # líneas del campo de este partido (no siempre 105 x 68)
        cam, info = fixedcal.calibrate(clicks, px, meta["width"], meta["height"])
        print(f"Cámara fija: f={cam.f:.0f}px k1={cam.k1:+.3f} k2={cam.k2:+.3f} posición={cam.position.round(1)} "
              f"explica {info['explained']:.0%} de las líneas, rms {cam.rms_px:.1f}px")
        meta["fixed_camera"] = cam.to_dict()
        meta["calibration"] = dict(method="fixed", explained=info["explained"], clicks=len(clicks),
                                   line_points=info.get("n_line", 0), coverage=1.0)
        meta["homography_coverage"] = 1.0
        Hu = np.linalg.inv(cam.H_undist); Hu /= Hu[2, 2]
        homs_path = out / "homographies.csv"
        backup = out / "homographies_keypoints.csv"
        if not backup.exists() and homs_path.exists():
            shutil.copy(homs_path, backup)
        pd.DataFrame([dict(frame=f, segment=0, **{f"h{i}": v for i, v in enumerate(Hu.flatten())})
                      for f in range(n_frames)]).to_csv(homs_path, index=False)
        (out / "meta.json").write_text(json.dumps(meta, indent=2, default=float))
        py = sys.executable
        # Cámara fija: el movimiento de cámara es la identidad, así que se pueden unir tramos de seguimiento
        # (mismos colores y misma cinemática en el campo) sin pasada de flujo óptico.
        if not npz.exists():
            np.savez_compressed(npz, kp_xy=np.zeros((n_frames, 1, 2), np.float32), kp_conf=np.zeros((n_frames, 1), np.float32),
                                M=np.tile(np.eye(3), (n_frames, 1, 1)), ok=np.ones(n_frames, bool))
        st = subprocess.run([py, "stitch.py", a.clip, "--video", a.video, "--no-recompute"], cwd=ROOT,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        print("Seguimiento temporal:", st.stdout.strip().splitlines()[-1] if st.returncode == 0 and st.stdout.strip() else f"omitido ({st.returncode})")
        subprocess.run([py, "analyze.py", a.video, "--reuse", "--no-auto-anchor"], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
        subprocess.run([py, "export_web.py", a.clip, "--video", a.video], cwd=ROOT, check=True)
        sys.exit(0)
    meta.pop("fixed_camera", None)

    cached = np.load(npz) if npz.exists() else None
    guardado = camera.movimiento_guardado(out / "camera_flow.npz", n_frames) if a.manual and cached is None else None
    if a.reuse_camera and cached is not None and len(cached["M"]) >= n_frames:
        kp_xy, kp_conf, M, ok = (cached[k][:n_frames] for k in ("kp_xy", "kp_conf", "M", "ok"))
    elif guardado:                                       # el análisis ya midió la cámara: no se recorre el vídeo otra vez
        M, ok = guardado
        kp_xy, kp_conf = np.full((n_frames, 32, 2), np.nan, np.float32), np.full((n_frames, 32), np.nan, np.float32)
    else:
        boxes = {f: g[["x1", "y1", "x2", "y2"]].to_numpy() for f, g in dets.groupby("frame")}
        model = None if a.manual else YOLO(str(PITCH_MODEL)).to(a.device)  # en manual basta el flujo óptico
        kp_xy, kp_conf, M, ok = camera.camera_pass(a.video, model, boxes, a.device, max_frames=n_frames)
        np.savez_compressed(npz, kp_xy=kp_xy, kp_conf=kp_conf, M=M, ok=ok)

    Hs, diag = camera.solve(kp_xy, kp_conf, M, ok, meta["width"], meta["height"], meta["fps"], manual=manual)
    diag["method"] = "manual" if a.manual else "camera_motion"
    if a.manual:
        # cámara que gira sin cambiar de sitio: una sola posición, y las líneas corrigen entre las imágenes marcadas
        # (analytics/marcas.py). Se queda solo si encaja mejor que llevar los puntos con el movimiento.
        try:
            from analytics import marcas
            from analytics.calib_check import check
            de_serie = from_profile({"format": ficha.get("format")})
            # con las medidas de serie, se miden a la vez que la cámara; si el entrenador puso las suyas, se respetan
            medir = (pitch.length, pitch.width) == (de_serie.length, de_serie.width)
            cajas = {f: g[["x1", "y1", "x2", "y2"]].to_numpy() for f, g in dets.groupby("frame")}
            flujo = marcas.Flujo(np.arange(n_frames), M, ok, meta["width"])
            if (out / "camera_flow.npz").exists():           # el medido al analizar es mejor que el de esta pasada
                cf = np.load(out / "camera_flow.npz")
                if len(cf["frames"]) and cf["frames"][-1] >= 0.98 * n_frames - 5:
                    flujo = marcas.Flujo(cf["frames"], cf["M"], cf["ok"], meta["width"])
            ultimo = [-1]

            def avance(x):
                if round(100 * x) != ultimo[0]:
                    ultimo[0] = round(100 * x)
                    print(f"\rcámara: {ultimo[0]}%", end="", flush=True)
            r = marcas.calibrar(a.video, manual, cajas, flujo, pitch,
                                meta["width"], meta["height"], meta["fps"], n_frames,
                                progreso=avance, medidas=medir, plano_png=out / "plano_campo.png")
            print()
            if r and r[0]:
                from dataclasses import replace
                nuevo = replace(pitch, **r[1]["pitch"]) if r[1].get("pitch") else pitch
                Hd = marcas.para_dibujar(r[0], r[1].get("lens"), meta["width"], meta["height"], nuevo)
                va = check(a.video, Hs, pitch, n_frames=40).get("advantage") or 0
                vb = check(a.video, Hd, nuevo, n_frames=40).get("advantage") or 0
                # misma vara para los dos: encaje medio en todo el vídeo, contando los huecos como cero
                pa, pb = va * len(Hs) / n_frames, vb * len(r[0]) / n_frames
                print(f"Encaje con las líneas: puntos llevados {va:.2f} ({len(Hs) / n_frames:.0%} del vídeo), "
                      f"cámara única {vb:.2f} ({len(r[0]) / n_frames:.0%})")
                if pb > pa or vb > va + 0.1:
                    Hs, diag = r[0], dict(r[1], previous_advantage=round(va, 3), pitch_from=[pitch.length, pitch.width])
        except Exception as e:  # noqa: BLE001 — la calibración de siempre ya está hecha
            print(f"\ncámara única no disponible: {str(e)[:200]}")
    print("Calibración:", diag)

    homs_path = out / "homographies.csv"
    backup = out / "homographies_keypoints.csv"
    if not backup.exists() and homs_path.exists():
        shutil.copy(homs_path, backup)
    seg = np.cumsum(~ok)
    rows = [dict(frame=f, segment=int(seg[f]), **{f"h{i}": v for i, v in enumerate((H / H[2, 2]).flatten())})
            for f, H in sorted(Hs.items())]
    homs_df = pd.DataFrame(rows)
    if diag["method"] == "marcas":
        homs_df["source"] = "marcas"                     # metrics.compute no la vuelve a suavizar ni a filtrar
    homs_df.to_csv(homs_path, index=False)
    meta["calibration"] = diag
    meta["homography_coverage"] = diag["coverage"]
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=float))

    py = sys.executable
    subprocess.run([py, "analyze.py", a.video, "--reuse", "--no-auto-anchor"], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
    subprocess.run([py, "export_web.py", a.clip, "--video", a.video], cwd=ROOT, check=True)
