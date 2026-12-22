"""Análisis del movimiento (EXPERIMENTAL): estudio del gesto de un jugador en un clip cercano (carrera, golpeo, gesto de portero, aterrizajes).

Fase inicial de desarrollo. No es un producto sanitario: no diagnostica, previene ni trata lesiones.

Uso:
  # un clip suelto (sigue a la persona más grande del primer fotograma)
  .venv/bin/python -m analytics.movimiento.analizar clip.mp4 --inicio 437 --fin 445
  # un tramo de un partido ya analizado, eligiendo al jugador por su track_id de Pizarra
  .venv/bin/python -m analytics.movimiento.analizar --partido output/0bfacc_0 --track 12 --inicio 3 --fin 9

Salida en --salidas/<nombre>/ (por defecto web/data/movimiento/): informe.html, video.mp4 (con esqueleto), metricas.json, poses.npz.
Opciones: --comparar-yolo calcula también la rodilla con yolo11m-pose.pt (AGPL, solo como referencia local).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parents[1]

from .informe import _limpio, escribir_html, video_anotado  # noqa: E402
from .metricas import analizar  # noqa: E402
from .pose2d import poses_de_video  # noqa: E402


def cajas_de_partido(carpeta: Path, track: int, inicio: float, fin: float, video: Path | None = None):
    """Lee detections.csv de un análisis de Pizarra y devuelve el vídeo y {fotograma relativo: caja} interpolando los
    fotogramas saltados (frame_stride) y ampliando la caja un 10 % (las del detector de jugadores son ajustadas)."""
    import csv
    meta = json.loads((carpeta / "meta.json").read_text())
    fps = float(meta["fps"])
    candidatos = ([video] if video else []) + [carpeta / meta["video"], RAIZ / "uploads" / meta["video"], carpeta.parent / meta["video"],
                                                  RAIZ / "sports/examples/soccer/data" / meta["video"]]
    video = next((c for c in candidatos if c.exists()), None)
    if video is None:
        raise SystemExit(f"No encuentro el vídeo {meta['video']}; pásalo con --video")
    f0, f1 = int(round(inicio * fps)), int(round(fin * fps))
    filas = {}
    with open(carpeta / "detections.csv") as fh:
        for r in csv.DictReader(fh):
            if int(r["track_id"]) == track and f0 <= int(r["frame"]) < f1:
                filas[int(r["frame"]) - f0] = [float(r[k]) for k in ("x1", "y1", "x2", "y2")]
    if len(filas) < 2:
        raise SystemExit(f"El track {track} no aparece entre {inicio} y {fin} s")
    ks = np.array(sorted(filas))
    B = np.array([filas[k] for k in ks])
    cajas = {}
    for k in range(ks[0], ks[-1] + 1):
        c = np.array([np.interp(k, ks, B[:, j]) for j in range(4)])
        cx, cy, w, h = (c[0] + c[2]) / 2, (c[1] + c[3]) / 2, (c[2] - c[0]) * 1.1, (c[3] - c[1]) * 1.1
        cajas[k] = [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, 1.0]
    return video, cajas


def comparar_yolo(frames, cajas, res, fps):
    """Ángulo de rodilla con yolo11m-pose (17 puntos) en el mismo recorte, para comparar. Devuelve la diferencia media."""
    from ultralytics import YOLO
    from .metricas import _serie_suave, angulo
    modelo = YOLO(str(RAIZ / "yolo11m-pose.pt"))
    rod = {"i": [], "d": []}
    for img, c in zip(frames, cajas):
        kp = None
        if not np.isnan(c).any():
            x1, y1, x2, y2 = [int(v) for v in c]
            m = 0.3 * (y2 - y1)
            x1, y1 = max(0, int(x1 - m)), max(0, int(y1 - m))
            r = modelo(img[y1:int(y2 + m), x1:int(x2 + m)], verbose=False)[0]
            if r.keypoints is not None and len(r.boxes):
                i = int(np.argmax(r.boxes.conf.cpu().numpy()))
                kp = r.keypoints.xy[i].cpu().numpy() + [x1, y1]
        for l, (a, b, cc) in (("i", (11, 13, 15)), ("d", (12, 14, 16))):
            rod[l].append(180 - angulo(kp[a], kp[b], kp[cc]) if kp is not None else np.nan)
    out = {}
    for l in "id":
        y = _serie_suave(np.array(rod[l], float), fps)
        x = np.array(res["series"][f"rodilla_{l}"], float)
        ok = ~np.isnan(x) & ~np.isnan(y)
        out[f"rodilla_{l}"] = dict(dif_media_abs=float(np.mean(np.abs(x[ok] - y[ok]))) if ok.any() else None,
                                   fotogramas=int(ok.sum()))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", nargs="?", type=Path)
    ap.add_argument("--partido", type=Path, help="carpeta output/<id> de un análisis de Pizarra")
    ap.add_argument("--track", type=int, help="track_id del jugador (con --partido)")
    ap.add_argument("--inicio", type=float, default=0.0, help="segundo de inicio del tramo")
    ap.add_argument("--fin", type=float, help="segundo final del tramo (recomendado ≤ 15 s)")
    ap.add_argument("--caja", type=float, nargs=4, metavar=("X1", "Y1", "X2", "Y2"),
                    help="caja aproximada del jugador en el primer fotograma si hay varias personas")
    ap.add_argument("--nombre", help="nombre de la carpeta de salida")
    ap.add_argument("--salidas", type=Path, default=RAIZ / "web" / "data" / "movimiento")
    ap.add_argument("--cpu", action="store_true", help="no usar CoreML")
    ap.add_argument("--volver", help="enlace «Volver» en el informe (lo pone la app)")
    ap.add_argument("--comparar-yolo", action="store_true")
    a = ap.parse_args()

    cajas_fijas = None
    if a.partido:
        if a.track is None or a.fin is None:
            ap.error("--partido necesita --track y --fin")
        video, cajas_fijas = cajas_de_partido(a.partido, a.track, a.inicio, a.fin, a.video)
        origen = f"{a.partido.name}, jugador {a.track}"
    elif a.video:
        video = a.video
        origen = video.name
    else:
        ap.error("indica un vídeo o --partido")
    nombre = a.nombre or f"{Path(video).stem}_{int(a.inicio)}"
    out = a.salidas / nombre
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    print(f"Pose 2D en {video} …")
    r = poses_de_video(Path(video), a.inicio, a.fin, caja_inicial=a.caja, cajas_por_fotograma=cajas_fijas,
                       coreml=not a.cpu)
    if len(r["frames"]) == 0 or np.isnan(r["pts"]).all():
        raise SystemExit("No se encontró a ninguna persona en el tramo")
    t_pose = time.time() - t0
    # tramo analizado de verdad (un cambio de plano lo acorta por delante o por detrás)
    ini_real = float(r.get("inicio", a.inicio))
    fin_real = ini_real + len(r["frames"]) / r["fps"]
    origen = f"{origen}, {ini_real:.1f}–{fin_real:.1f} s"
    res = analizar(r["pts"], r["conf"], r["cajas"], r["fps"])
    if r.get("corte_s") is not None:
        res["avisos"].insert(0, f"Cambio de plano a los {r['corte_s']:.2f} s del vídeo: el análisis se detiene ahí.")
    if abs(r.get("inicio", a.inicio) - a.inicio) > 1e-6:
        res["avisos"].insert(0, f"Cambio de plano al principio: el análisis empieza en {r['inicio']:.2f} s.")
    print("Vídeo anotado …")
    video_anotado(r["frames"], res["P_dibujo"], r["conf"], res["apoyos"], out / "video.mp4", r["fps"])
    if a.comparar_yolo:
        print("Comparando con yolo11m-pose (referencia) …")
        res["comparacion_yolo"] = comparar_yolo(r["frames"], r["cajas"], res, r["fps"])
    np.savez_compressed(out / "poses.npz", pts=r["pts"], conf=r["conf"], cajas=r["cajas"], P=res["P"], fps=r["fps"])
    guardar = {k: v for k, v in res.items() if k not in ("P", "P_dibujo")}
    guardar["tramo"] = dict(inicio_s=round(float(r.get("inicio", a.inicio)), 2), fin_s=round(fin_real, 2), track=a.track, origen=origen)
    guardar["rendimiento"] = dict(segundos_pose=round(t_pose, 1), fps_proceso=round(len(r["frames"]) / t_pose, 1))
    (out / "metricas.json").write_text(json.dumps(_limpio(guardar), ensure_ascii=False, indent=1))
    escribir_html(res, out / "informe.html", "video.mp4", nombre, origen, a.volver)
    print(f"Listo en {time.time() - t0:.0f} s → {out / 'informe.html'}")
    print(json.dumps(_limpio({k: guardar[k] for k in ("cadencia_ppm", "altura_px", "conf_media_piernas", "reparto_vista",
                                                       "asimetria", "gestos", "avisos", "rendimiento")}
                             | ({"comparacion_yolo": res["comparacion_yolo"]} if a.comparar_yolo else {})),
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
