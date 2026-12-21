"""EXPERIMENTAL: orientación corporal al recibir y escaneos de cabeza antes de recibir un pase.

Para cada pase completado (events «pass» con src → dst del mismo equipo) se busca el momento en que el receptor toma
el balón (possession) y se analiza al receptor con un modelo de pose (Ultralytics, COCO) en los 3 s anteriores:
  - Orientación corporal al recibir (fiable desde ~60 px de alto: hombros 88–100 %, tests/eval_cabeza_por_tamano.py):
    la normal a la línea de hombros, con el sentido dado por la cara (nariz visible = mira a la cámara), se lleva al
    campo con la calibración del fotograma y se compara con la dirección de ataque de su equipo:
    «de cara» (< 60°), «de lado» (60–120°) o «de espaldas» (> 120°) a la portería rival.
  - Escaneos (experimental: la nariz solo se ve en el 20–65 % de los recortes): giro de cabeza = cambio rápido de la
    posición de la nariz respecto al centro de los hombros (≥ 0,35 anchos de hombro en ≤ 0,5 s). Se informa también
    de cuántos fotogramas se pudieron medir; si son pocos, no se da número.
Uso: .venv/bin/python tools/escaneo.py <id> [--max 40] [--hoja salida.jpg]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
WIN_S, STEP = 3.0, 2                    # ventana antes de recibir y cada cuántos fotogramas se mira
MIN_H = 60                              # alto mínimo del jugador (px) para medir


def H_at(homs: dict, f: int):
    hs = homs.get("H") or []
    k = int(round(f / max(1, homs.get("step", 1))))
    for d in range(0, 30):
        for j in (k - d, k + d):
            if 0 <= j < len(hs) and hs[j] is not None:
                return np.asarray(hs[j], float).reshape(3, 3)
    return None


def to_pitch(H, p):
    q = H @ np.array([p[0], p[1], 1.0])
    return q[:2] / q[2]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("clip"); ap.add_argument("--max", type=int, default=40)
    ap.add_argument("--hoja", type=Path, default=None)
    ap.add_argument("--export", action="store_true", help="clips + predicciones para etiquetar (web/etiquetar.html)")
    a = ap.parse_args()
    from ultralytics import YOLO
    from analytics.tactics import _directions
    d = json.loads((ROOT / "web" / "data" / f"{a.clip}.json").read_text())
    fps, n = float(d["meta"]["fps"]), int(d["meta"]["frames"])
    poss, boxes, tracks = d["possession"], d["boxes"], d["tracks"]
    tr = pd.read_csv(ROOT / "output" / a.clip / "tracks.csv", usecols=["frame", "x", "y", "team_label", "role"])
    from analytics import partes
    partes.poner(d["meta"])
    dirs = _directions(tr.rename(columns={}), n, fps)              # dirs[f, k] = +1 si el equipo k defiende x=0
    meta = json.loads((ROOT / "output" / a.clip / "meta.json").read_text())
    cap = cv2.VideoCapture(meta.get("video_path") or str(ROOT / "uploads" / f"{a.clip}.mp4"))
    model = YOLO("yolo11m-pose.pt")

    def box_of(i, f):
        for b in boxes[f] if 0 <= f < len(boxes) else []:
            if b[0] == i:
                return b[1:5]
        return None

    def chain_back(i, fr, f_start):
        """Cajas del receptor hacia atrás desde que recibe: el jugador suele cambiar de identidad (tramo nuevo) justo
        antes, así que se encadena por posición la caja más cercana del mismo equipo, fotograma a fotograma."""
        team = tracks[i].get("team")
        cur = box_of(i, fr); out = {fr: cur}
        for f in range(fr - 1, f_start - 1, -1):
            if cur is None or not (0 <= f < len(boxes)):
                break
            cx, cy, hh = (cur[0] + cur[2]) / 2, cur[3], cur[3] - cur[1]
            best, bd = None, 0.6 * hh                      # como mucho 0,6 alturas de cuerpo entre fotogramas
            for bb in boxes[f]:
                j = bb[0]
                if j < 0 or j >= len(tracks) or tracks[j].get("team") != team:
                    continue
                dd = np.hypot((bb[1] + bb[3]) / 2 - cx, bb[4] - cy)
                if dd < bd:
                    best, bd = bb[1:5], dd
            if best is not None:
                cur = best
            out[f] = best
        return out

    recs = []
    for e in d["events"]:
        if e.get("type") != "pass" or e.get("dst") is None or e["dst"] < 0:
            continue
        dst, f0 = int(e["dst"]), int(e["frame"])
        if tracks[dst].get("team") != tracks[int(e["src"])].get("team"):
            continue
        fr = next((f for f in range(f0, min(n, f0 + int(3 * fps))) if poss[f] == dst), None)
        b = box_of(dst, fr) if fr is not None else None
        if b is not None and b[3] - b[1] >= MIN_H:
            recs.append((fr, dst, b[3] - b[1]))
    recs = sorted(recs, key=lambda r: -r[2])[: a.max]            # los jugadores más grandes primero
    out, sheet = [], []
    for fr, i, h in sorted(recs):
        yaw, frames_ok, face_dir = [], 0, None
        chain = chain_back(i, fr, max(0, fr - int(WIN_S * fps)))
        for f in sorted(range(fr, max(0, fr - int(WIN_S * fps)) - 1, -STEP)):   # contando desde la recepción
            b = chain.get(f)
            if b is None:
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, f); ok, img = cap.read()
            if not ok:
                continue
            x1, y1, x2, y2 = b; bh, bw = y2 - y1, x2 - x1
            ox, oy = max(0, int(x1 - .3 * bw)), max(0, int(y1 - .15 * bh))
            c = img[oy:int(y2 + .1 * bh), ox:int(x2 + .3 * bw)]
            if c.size == 0:
                continue
            sc = max(1.0, 320 / c.shape[0]); cz = cv2.resize(c, None, fx=sc, fy=sc)
            r = model(cz, verbose=False, imgsz=320)[0]
            if r.keypoints is None or len(r.keypoints.conf) == 0:
                continue
            kp = r.keypoints.xy[0].cpu().numpy() / sc + [ox, oy]; cf = r.keypoints.conf[0].cpu().numpy()
            if cf[5] < 0.5 or cf[6] < 0.5:
                continue
            ls, rs = kp[5], kp[6]; mid = (ls + rs) / 2; wsh = np.linalg.norm(ls - rs) + 1e-6
            if cf[0] > 0.5:
                yaw.append((f, float((kp[0, 0] - mid[0]) / wsh))); frames_ok += 1
            if f == fr or (face_dir is None and f >= fr - STEP):
                # giro del cuerpo respecto a la cámara: anchura aparente de hombros / anchura de frente (≈ 0,23 del alto)
                cos_t = float(np.clip(wsh / (0.23 * bh), 0, 1)); sin_t = float(np.sqrt(1 - cos_t ** 2))
                facing_cam = cf[0] > 0.5 or ls[0] > rs[0]           # cara visible, o hombro izquierdo a la derecha
                lat = 0.0
                if cf[0] > 0.5:
                    lat = np.sign(kp[0, 0] - mid[0])                # de lado: hacia donde apunta la nariz
                elif max(cf[3], cf[4]) > 0.5:
                    lat = -1.0 if cf[3] > cf[4] else 1.0             # se ve la oreja izquierda → mira a la derecha de la imagen
                if sin_t > 0.5 and lat == 0:
                    face_dir = None                                 # de lado pero sin saber hacia dónde
                else:
                    v_img = np.array([lat * sin_t, cos_t if facing_cam else -cos_t])   # abajo en la imagen = hacia la cámara
                    foot = np.array([(x1 + x2) / 2, y2]); H = H_at(d["homs"], f)
                    if H is not None:
                        p0, p1 = to_pitch(H, foot), to_pitch(H, foot + 0.3 * bh * v_img)
                        face_dir = p1 - p0
                if f == fr:
                    sheet.append(cv2.resize(c, (120, int(120 * c.shape[0] / max(1, c.shape[1])))) if len(sheet) < 12 else None)
        k = 0 if tracks[i].get("team") == "A" else 1
        orient = None
        if face_dir is not None and np.linalg.norm(face_dir) > 1e-6:
            attack = np.array([1.0, 0.0]) * (1 if dirs[min(fr, n - 1), k] > 0 else -1)   # defiende x=0 → ataca +x
            ang = float(np.degrees(np.arccos(np.clip(np.dot(face_dir, attack) / np.linalg.norm(face_dir), -1, 1))))
            orient = "de cara" if ang < 60 else "de lado" if ang < 120 else "de espaldas"
        scans = None
        if frames_ok >= max(5, 0.4 * WIN_S * fps / STEP):
            ys = np.array(yaw)
            scans = 0; last = -1e9
            for j in range(1, len(ys)):
                back = [y for (ff, y) in ys[max(0, j - int(0.5 * fps / STEP)):j]]
                if back and abs(ys[j][1] - np.median(back)) >= 0.35 and ys[j][0] - last > 0.5 * fps:
                    scans += 1; last = ys[j][0]
        out.append(dict(fotograma=fr, t=round(fr / fps, 1), jugador=tracks[i].get("label"), equipo=tracks[i].get("team"),
                        alto_px=int(h), orientacion=orient, escaneos=scans, fotogramas_cabeza=frames_ok,
                        _yaw=yaw, _chain=chain, _ataca=float(1 if dirs[min(fr, n - 1), k] > 0 else -1)))
    if a.export:
        export(a.clip, out, d, cap, fps)
    df = pd.DataFrame([{k: v for k, v in o.items() if not k.startswith("_")} for o in out])
    print(df.to_string(index=False))
    if len(df):
        print("\nOrientación al recibir:", df["orientacion"].value_counts(dropna=False).to_dict())
        sc = df["escaneos"].dropna()
        print(f"Escaneos medibles en {len(sc)} de {len(df)} recepciones; media {sc.mean():.1f} en los 3 s previos" if len(sc) else "Escaneos: no medibles")
    if a.hoja and sheet:
        tiles = [t for t in sheet if t is not None]
        hmax = max(t.shape[0] for t in tiles)
        cv2.imwrite(str(a.hoja), np.hstack([cv2.copyMakeBorder(t, 0, hmax - t.shape[0], 0, 2, cv2.BORDER_CONSTANT) for t in tiles]))


def export(clip: str, out: list, d: dict, cap, fps: float) -> None:
    """Un clip por recepción (3 s antes → 0,7 s después, a media velocidad, siguiendo al receptor, con una flecha hacia
    donde ataca su equipo) y recepciones.json con las predicciones, para etiquetarlas en web/etiquetar.html."""
    import subprocess
    import tempfile
    from analytics.media import ffmpeg_exe
    dst = ROOT / "web" / "data" / "escaneo" / clip
    dst.mkdir(parents=True, exist_ok=True)
    items = []
    for k, o in enumerate(out):
        fr, chain = o["fotograma"], o["_chain"]
        f0, f1 = min(chain), fr + int(0.7 * fps)
        known = sorted(f for f, b in chain.items() if b is not None)
        if not known:
            continue
        hs = [chain[f][3] - chain[f][1] for f in known]; S = int(3.0 * np.median(hs))
        H = H_at(d["homs"], fr)
        last = None
        with tempfile.TemporaryDirectory() as tmp:
            for j, f in enumerate(range(f0, f1 + 1)):
                b = chain.get(f) or last or chain[known[0]]
                last = b if chain.get(f) else last
                cap.set(cv2.CAP_PROP_POS_FRAMES, f); ok, img = cap.read()
                if not ok:
                    break
                cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
                x0, y0 = int(np.clip(cx - S / 2, 0, max(0, img.shape[1] - S))), int(np.clip(cy - S / 2, 0, max(0, img.shape[0] - S)))
                c = cv2.resize(img[y0:y0 + S, x0:x0 + S], (360, 360))
                # flecha: hacia dónde ataca su equipo, en la imagen (la calibración pasa +x del campo a la imagen)
                if H is not None:
                    foot = np.array([(b[0] + b[2]) / 2, b[3]])
                    p = to_pitch(H, foot); q = np.linalg.inv(H) @ np.array([p[0] + 3 * o["_ataca"], p[1], 1.0])
                    v = q[:2] / q[2] - foot; v = v / (np.linalg.norm(v) + 1e-9)
                    cv2.arrowedLine(c, (40, 330), (int(40 + 50 * v[0]), int(330 + 50 * v[1])), (0, 255, 255), 4, tipLength=0.35)
                    cv2.putText(c, "ataca", (10, 300), 0, 0.6, (0, 255, 255), 2)
                bx = [(b[0] - x0) * 360 / S, (b[1] - y0) * 360 / S, (b[2] - x0) * 360 / S, (b[3] - y0) * 360 / S]
                cv2.rectangle(c, (int(bx[0]), int(bx[1])), (int(bx[2]), int(bx[3])), (255, 255, 255), 1)
                if f >= fr:
                    cv2.putText(c, "RECIBE", (230, 30), 0, 0.8, (0, 0, 255), 2)
                cv2.imwrite(f"{tmp}/{j:05d}.jpg", c)
            name = f"r{k:03d}.mp4"
            subprocess.run([ffmpeg_exe(), "-v", "error", "-y", "-framerate", str(fps / 2), "-i", f"{tmp}/%05d.jpg",
                            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", str(dst / name)], check=True)
        items.append(dict(id=k, clip=f"data/escaneo/{clip}/{name}", t=o["t"], fotograma=fr, jugador=o["jugador"],
                          equipo=o["equipo"], alto_px=o["alto_px"], pred_orientacion=o["orientacion"],
                          pred_escaneos=o["escaneos"], fotogramas_cabeza=o["fotogramas_cabeza"],
                          yaw=[[int(f), round(y, 3)] for f, y in o["_yaw"]]))
    (dst / "recepciones.json").write_text(json.dumps(dict(clip=clip, fps=fps, recepciones=items), ensure_ascii=False))
    print(f"{len(items)} clips en {dst}")


if __name__ == "__main__":
    main()
