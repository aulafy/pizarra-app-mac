"""Paquete anónimo para mejorar los modelos de Pizarra («Compartir para mejorar Pizarra»).

No se envía el vídeo: unos fotogramas repartidos por el partido, reducidos y con la cabeza de cada persona difuminada,
y las marcas que sirven para reentrenar (recuadros de personas con su equipo, balón y la calibración del campo de
ese fotograma). Sin nombres, equipos, fechas, lugares, rutas ni identificadores del partido. Más el informe anónimo
de calidad (tools/bench_report.py) y la constancia de la aceptación del acuerdo (DATA_CONTRIBUTION.md).

Uso: .venv/bin/python tools/share_contribution.py <id> [--n 30] [--out carpeta]   → escribe el .zip y dice dónde
"""
from __future__ import annotations

import argparse
import json
import secrets
import sys
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
AGREEMENT_VERSION = "DATA_CONTRIBUTION.md v1 (2026-11)"
WIDTH = 960                    # resolución de los fotogramas enviados
HEAD = 0.24                    # parte superior de cada recuadro que se difumina (cabeza)


def blur_heads(img: np.ndarray, boxes: list) -> np.ndarray:
    """Difumina la cabeza de cada persona: la parte de arriba de su recuadro, algo ensanchada."""
    out = img.copy()
    h, w = img.shape[:2]
    for x1, y1, x2, y2 in boxes:
        bw, bh = x2 - x1, y2 - y1
        a, b = int(max(0, x1 - 0.15 * bw)), int(min(w, x2 + 0.15 * bw))
        c, d = int(max(0, y1 - 0.1 * bh)), int(min(h, y1 + HEAD * bh))
        if b - a < 2 or d - c < 2:
            continue
        roi = out[c:d, a:b]
        k = max(3, (min(b - a, d - c) // 2) | 1)
        out[c:d, a:b] = cv2.GaussianBlur(cv2.resize(cv2.resize(roi, (max(1, (b - a) // 6), max(1, (d - c) // 6))),
                                                    (b - a, d - c)), (k, k), 0)
    return out


def build(mid: str, n: int = 30, out_dir: Path | None = None) -> Path:
    d = json.loads((ROOT / "web" / "data" / f"{mid}.json").read_text())
    meta = d["meta"]
    tracks, boxes_all = d["tracks"], d["boxes"]
    hp = ROOT / "output" / mid / "homs_final.npz"
    Hs = {}
    if hp.exists():
        z = np.load(hp)
        Hs = {int(f): h for f, h in zip(z["frames"], z["H"])}
    # fotogramas con personas, repartidos por todo el vídeo; mejor los que tienen calibración fiable
    cand = [f for f, b in enumerate(boxes_all) if len(b) >= 4]
    if not cand:
        raise SystemExit("No hay fotogramas con jugadores detectados en este partido.")
    good = [f for f in cand if f in Hs]
    pool = good if len(good) >= n else cand
    pick = [pool[int(i)] for i in np.linspace(0, len(pool) - 1, min(n, len(pool)))]
    s = WIDTH / meta["width"]
    cap = cv2.VideoCapture(str(ROOT / meta["video_path"]) if not Path(meta["video_path"]).is_absolute() else meta["video_path"])
    anon = secrets.token_hex(6)                                # identificador del paquete, sin relación con el partido
    team_of = lambda i: (tracks[i].get("team") if i >= 0 and i < len(tracks) else None)  # noqa: E731
    labels, images = [], {}
    for k, f in enumerate(pick):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, img = cap.read()
        if not ok:
            continue
        bx = boxes_all[f]
        people = [[float(b[1]), float(b[2]), float(b[3]), float(b[4])] for b in bx]
        img = blur_heads(img, people)
        img = cv2.resize(img, (WIDTH, int(round(meta["height"] * s))), interpolation=cv2.INTER_AREA)
        name = f"img_{k:03d}.jpg"
        images[name] = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes()
        ball = d["ball"][f] if f < len(d["ball"]) else None
        H = Hs.get(f)
        labels.append(dict(
            image=name,
            people=[dict(box=[round(v * s, 1) for v in p], team=(team_of(b[0]) if b[0] >= 0 else (b[5] if len(b) > 5 else None)),
                         role=(tracks[b[0]].get("role") if 0 <= b[0] < len(tracks) else None)) for p, b in zip(people, bx)],
            ball=[round(ball[0] * s, 1), round(ball[1] * s, 1)] if ball and ball[4] else None,
            # calibración del campo: homografía imagen (ya reducida) → campo en metros, si este fotograma la tiene fiable
            homography=(np.asarray(H, float) @ np.diag([1 / s, 1 / s, 1.0])).round(8).tolist() if H is not None else None,
        ))
    cap.release()
    from tools.bench_report import build as bench
    try:
        quality = bench(mid)
        quality.pop("pizarra_commit", None)
    except Exception:  # noqa: BLE001
        quality = None
    prof = meta.get("profile") or {}
    manifest = dict(
        package=anon, created=time.strftime("%Y-%m"),         # solo año y mes
        agreement=dict(accepted=True, version=AGREEMENT_VERSION,
                       statement="El remitente declara tener derecho a ceder este material y el permiso de las personas "
                                 "que aparecen o de sus representantes legales, y acepta DATA_CONTRIBUTION.md."),
        content="fotogramas reducidos con las cabezas difuminadas y sus marcas; sin vídeo, nombres, equipos, fechas ni lugares",
        video=dict(width=WIDTH, pitch_format=prof.get("format"), pitch_m=[prof.get("length"), prof.get("width")],
                   fixed_camera=bool(meta.get("fixed_camera"))),
        frames=len(labels),
    )
    out_dir = out_dir or (Path.home() / "Downloads")
    out_dir.mkdir(parents=True, exist_ok=True)
    zp = out_dir / f"pizarra-aportacion-{anon}.zip"
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=1))
        zf.writestr("labels.json", json.dumps(labels, ensure_ascii=False))
        if quality:
            zf.writestr("calidad.json", json.dumps(quality, ensure_ascii=False, indent=1, default=str))
        for name, data in images.items():
            zf.writestr(f"images/{name}", data)
        zf.writestr("LEEME.txt", "Paquete anónimo para mejorar Pizarra. Envíalo a learntouseai@gmail.com.\n"
                                 "Anonymous package to improve Pizarra. Send it to learntouseai@gmail.com.\n"
                                 f"Condiciones / terms: DATA_CONTRIBUTION.md · {AGREEMENT_VERSION}\n")
    return zp


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("clip"); ap.add_argument("--n", type=int, default=30); ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    print(build(a.clip, a.n, a.out))
