"""Dataset de calibración de campos amateur para reentrenar PnLCalib.

Cada muestra es un fotograma (guardado a 960x540, la resolución de entrada de PnLCalib) con su
homografía imagen->campo en metros (origen en el córner, 105x68) y un estado:
  pending   sin propuesta todavía
  proposed  propuesta automática (calibración del partido o propagada desde fotogramas aprobados)
  approved  revisada y aprobada (también si se corrigió a mano)
  rejected  descartada (no se ven líneas suficientes, plano raro…)

Las propuestas se propagan desde los fotogramas aprobados con el movimiento de cámara medido
(camera.npz), así cada aprobación mejora las propuestas de sus vecinos.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DS = ROOT / "web" / "dataset"
LABELS = DS / "labels.json"
IMG_W, IMG_H = 960, 540
_lock = threading.Lock()


def load() -> list[dict]:
    return json.loads(LABELS.read_text()) if LABELS.exists() else []


def save(items: list[dict]) -> None:
    DS.mkdir(parents=True, exist_ok=True)
    tmp = LABELS.with_suffix(".tmp")
    tmp.write_text(json.dumps(items, ensure_ascii=False))
    tmp.replace(LABELS)


def _scale_to_small(H_full: np.ndarray, full_w: int) -> np.ndarray:
    """H imagen->campo de la resolución completa a la de 960x540."""
    s = full_w / IMG_W
    H = H_full @ np.diag([s, s, 1.0])
    return H / H[2, 2]


def _chain(M: np.ndarray, ok: np.ndarray):
    n = len(M)
    seg = np.cumsum(~ok)
    C = np.zeros_like(M)
    for t in range(n):
        C[t] = np.eye(3) if (t == 0 or not ok[t]) else M[t] @ C[t - 1]
        C[t] /= C[t][2, 2]
    return C, seg


def select_frames(video: str, n_target: int, min_gap_s: float = 4.0, step: int = 15, relaxed: bool = False) -> list[int]:
    """Fotogramas repartidos por el vídeo, priorizando los que tienen más líneas blancas visibles."""
    from .refine import line_mask
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    scores = []
    for f in range(0, n, step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, img = cap.read()
        if not ok:
            break
        small = cv2.resize(img, (IMG_W, IMG_H))
        lines, grass = line_mask(small, None, relaxed=relaxed)
        scores.append((f, int(lines.sum()), float(grass.mean())))
    cap.release()
    # cubos temporales: en cada uno, el fotograma con más líneas (y algo de césped)
    gap = int(min_gap_s * fps)
    buckets = max(1, n // max(gap, n // n_target))
    chosen = []
    for b in range(buckets):
        lo, hi = b * n / buckets, (b + 1) * n / buckets
        cand = [s for s in scores if lo <= s[0] < hi and s[2] > (0.15 if relaxed else 0.25) and s[1] > 200]
        if cand:
            chosen.append(max(cand, key=lambda s: s[1])[0])
    return chosen[:n_target] if len(chosen) <= n_target else [chosen[int(i)] for i in np.linspace(0, len(chosen) - 1, n_target)]


def add_clip(clip: str, video: str, frames: list[int], homs_final: Path | None) -> int:
    """Guarda los fotogramas (960x540) y crea sus muestras, con propuesta si hay calibración."""
    (DS / "images").mkdir(parents=True, exist_ok=True)
    byf = {}
    if homs_final and homs_final.exists():
        z = np.load(homs_final)
        byf = {int(f): H for f, H in zip(z["frames"], z["H"])}
    cap = cv2.VideoCapture(video)
    full_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    have = {it["id"] for it in load()}
    new_items = []
    # 1) guardar las imágenes (lento) sin tocar todavía labels.json
    for f in frames:
        sid = f"{clip}_{f:06d}"
        if sid in have:
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, img = cap.read()
        if not ok:
            continue
        cv2.imwrite(str(DS / "images" / f"{sid}.jpg"), cv2.resize(img, (IMG_W, IMG_H)), [cv2.IMWRITE_JPEG_QUALITY, 92])
        H = byf.get(f)
        new_items.append(dict(id=sid, clip=clip, frame=int(f), status="proposed" if H is not None else "pending",
                              source="calibración del partido" if H is not None else None,
                              H=_scale_to_small(H, full_w).round(10).tolist() if H is not None else None))
    cap.release()
    # 2) leer, añadir y escribir de golpe (sin pausa: no se pierden aprobaciones hechas mientras tanto)
    with _lock:
        items = load()
        ids = {it["id"] for it in items}
        items += [x for x in new_items if x["id"] not in ids]
        save(items)
    return len(new_items)


def remove_clip(clip: str) -> int:
    """Quita las muestras y los fotogramas de un partido borrado."""
    if not LABELS.exists():
        return 0
    with _lock:
        items = load()
        fuera = [it for it in items if it.get("clip") == clip]
        if fuera:
            save([it for it in items if it.get("clip") != clip])
    for it in fuera:
        (DS / "images" / f"{Path(it['id']).name}.jpg").unlink(missing_ok=True)
    return len(fuera)


def propagate(clip: str) -> int:
    """Reproponer las muestras no revisadas del clip desde las aprobadas más cercanas (movimiento de cámara)."""
    cam = ROOT / "output" / clip / "camera.npz"
    if not cam.exists():
        return 0
    z = np.load(cam)
    C, seg = _chain(z["M"], z["ok"])
    meta = json.loads((ROOT / "output" / clip / "meta.json").read_text())
    s = meta["width"] / IMG_W
    S, Si = np.diag([s, s, 1.0]), np.diag([1 / s, 1 / s, 1.0])
    quad = np.float32([[96, 243], [864, 243], [864, 513], [96, 513]])
    with _lock:
        items = load()
        approved = sorted((it["frame"], np.array(it["H"])) for it in items if it["clip"] == clip and it["status"] == "approved" and it["H"])
        if not approved:
            return 0
        frames = np.array([a[0] for a in approved])
        n = 0
        for it in items:
            if it["clip"] != clip or it["status"] in ("approved", "rejected"):
                continue
            t = it["frame"]
            j = np.searchsorted(frames, t)
            cands = [k for k in (j - 1, j) if 0 <= k < len(frames) and seg[frames[k]] == seg[t]]
            if not cands:
                continue
            pts, wts = [], []
            for k in cands:
                a, Ha = frames[k], approved[k][1]
                # H pequeña -> completa, llevar del frame a al t, y volver a pequeña
                Hfull = Ha @ Si
                Ht = Hfull @ (C[a] @ np.linalg.inv(C[t]))
                Ht_small = Ht @ S
                pts.append(cv2.perspectiveTransform(quad.reshape(-1, 1, 2), Ht_small).reshape(-1, 2))
                wts.append(1.0 / (1 + abs(a - t)))
            q = np.average(np.stack(pts), axis=0, weights=wts).astype(np.float32)
            H = cv2.getPerspectiveTransform(quad, q).astype(np.float64)
            it["H"] = (H / H[2, 2]).round(10).tolist()
            it["status"] = "proposed"
            it["source"] = f"propagada desde {len(cands)} aprobada(s)"
            n += 1
        save(items)
    return n


def update(sid: str, status: str | None, H: list | None) -> dict | None:
    with _lock:
        items = load()
        it = next((x for x in items if x["id"] == sid), None)
        if it is None:
            return None
        if H is not None:
            it["H"] = H
            it["source"] = "corregida a mano"
        if status in ("pending", "proposed", "approved", "rejected"):
            it["status"] = status
        save(items)
        return it
