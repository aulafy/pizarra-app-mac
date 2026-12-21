"""Compara las personas del detector YOLO con las de RF-DETR (analytics.pipeline.detect, persons=yolo|rfdetr) en
fotogramas repartidos de un vídeo sin anotar: personas por fotograma (confianza ≥ person_conf), cajas solo de uno u
otro, y una imagen lado a lado por fotograma (verde = YOLO, magenta = RF-DETR) para revisarlas a ojo.
Uso: python tests/comparar_detectores.py video.mp4 --salida output/comparar [--n 12]
"""
import argparse, json, sys
from dataclasses import replace
from pathlib import Path
import cv2, numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("video"); ap.add_argument("--salida", default="output/comparar")
    ap.add_argument("--n", type=int, default=12); ap.add_argument("--device", default="cuda"); ap.add_argument("--backend", default="torch")
    a = ap.parse_args()
    import supervision as sv
    from analytics.pipeline import BALL, Settings, detect, load_models
    s = Settings(device=a.device, backend=a.backend, half=a.device == "cuda"); det, _, kw, _, _ = load_models(s)
    out = Path(a.salida); out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(a.video); tot = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); res = []
    for f in np.linspace(0.05 * tot, 0.95 * tot, a.n).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(f)); ok, im = cap.read()
        if not ok:
            continue
        r = {}; vis = []
        for k in ("yolo", "rfdetr"):
            d = detect(det, im, replace(s, persons=k, multiscale="on"), kw)
            p = d[(d.class_id != BALL) & (d.confidence >= s.person_conf)]; r[k] = p
            v = im.copy()
            for b in p.xyxy.astype(int):
                cv2.rectangle(v, tuple(b[:2]), tuple(b[2:]), (0, 255, 0) if k == "yolo" else (255, 0, 255), 2)
            cv2.putText(v, f"{k}: {len(p)}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3); vis.append(v)
        m = sv.box_iou_batch(r["yolo"].xyxy, r["rfdetr"].xyxy) if len(r["yolo"]) and len(r["rfdetr"]) else np.zeros((len(r["yolo"]), len(r["rfdetr"])))
        solo_y = int((m.max(1) < 0.5).sum()) if m.size else len(r["yolo"]); solo_r = int((m.max(0) < 0.5).sum()) if m.size else len(r["rfdetr"])
        row = dict(frame=int(f), yolo=len(r["yolo"]), rfdetr=len(r["rfdetr"]), solo_yolo=solo_y, solo_rfdetr=solo_r)
        res.append(row); print(json.dumps(row), flush=True)
        cv2.imwrite(str(out / f"f{f:06d}.jpg"), cv2.resize(np.vstack(vis), None, fx=0.5, fy=0.5), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print("media", {k: round(float(np.mean([x[k] for x in res])), 2) for k in ("yolo", "rfdetr", "solo_yolo", "solo_rfdetr")})
    (out / "resumen.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
