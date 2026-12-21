"""Marcador de la retransmisión: equipos (abreviaturas), reloj del partido y resultado, leídos con el OCR del sistema
(Apple Vision, en el propio Mac).

1. Localizar: en unos fotogramas repartidos se lee la franja superior (y la inferior) y se busca un reloj "mm:ss" con
   dos abreviaturas de 3 letras cerca. Eso da la caja del marcador.
2. Leer cada STEP_S segundos solo esa caja (ampliada): reloj, abreviaturas y los dos números del resultado. Entre los
   números suele ir el logotipo de la competición, que el OCR lee como un carácter más: con 3 cifras seguidas, la del
   medio es el logotipo.
3. Reloj: desfase entre el tiempo del vídeo y el del partido por tramos (cambia en el descanso o si el vídeo está
   cortado). Resultado: solo cambios confirmados por dos lecturas seguidas iguales; el gol fue ANTES del cambio (el
   grafismo se actualiza tras la celebración o la repetición).
4. Equipos: la abreviatura de cada lado se asigna a A/B por el color de su recuadro comparado con las equipaciones.

Sin marcador (vídeo amateur o grabación sin grafismos) devuelve available=False y no cambia nada.
"""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

STEP_S = 5.0
SIDE_MIN = 0.15        # confianza mínima para decir qué lado del marcador es cada equipo
CLOCK = re.compile(r"(?<!\d)(\d{1,3})[:.](\d{2})(?!\d)")
ABBR = re.compile(r"\b([A-Z]{3})\b")


def _vision():
    import Vision  # noqa: F401  (pyobjc-framework-Vision; solo en macOS)
    from Foundation import NSData  # noqa: F401
    return Vision, NSData


def ocr(img: np.ndarray) -> list[tuple[str, float, tuple[int, int, int, int]]]:
    """Textos con su confianza y su caja (x0, y0, x1, y1) en píxeles de `img`."""
    Vision, NSData = _vision()
    ok, buf = cv2.imencode(".png", img)
    data = NSData.dataWithBytes_length_(buf.tobytes(), len(buf))
    # «Accurate» falla en macOS 27 (error e5rt del motor neuronal) y antes se ignoraba el error: sin textos.
    # Si falla, se repite con «Fast».
    for nivel in (Vision.VNRequestTextRecognitionLevelAccurate, Vision.VNRequestTextRecognitionLevelFast):
        req = Vision.VNRecognizeTextRequest.alloc().init()
        req.setRecognitionLevel_(nivel)
        req.setUsesLanguageCorrection_(False)
        h = Vision.VNImageRequestHandler.alloc().initWithData_options_(data, None)
        ok_req, _err = h.performRequests_error_([req], None)
        if ok_req:
            break
    H, W = img.shape[:2]
    out = []
    for r in req.results() or []:
        c = r.topCandidates_(1)[0]
        bb = r.boundingBox()
        x0, y0 = bb.origin.x * W, (1 - bb.origin.y - bb.size.height) * H
        out.append((str(c.string()), float(c.confidence()),
                    (int(x0), int(y0), int(x0 + bb.size.width * W), int(y0 + bb.size.height * H))))
    return out


def _find_board(img: np.ndarray):
    """Caja del marcador en este fotograma (o None): reloj + dos abreviaturas cerca."""
    H, W = img.shape[:2]
    for y0, y1 in ((0, int(H * 0.25)), (int(H * 0.75), H)):
        band = cv2.resize(img[y0:y1], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        toks = [(t, c, tuple(v / 2 for v in b)) for t, c, b in ocr(band)]
        clocks = [(t, b) for t, c, b in toks if CLOCK.search(t)]
        for _, cb in clocks:
            ch = cb[3] - cb[1]
            near = [b for t, c, b in toks if ABBR.search(t) and abs((b[1] + b[3]) / 2 - (cb[1] + cb[3]) / 2) < 4 * ch
                    and abs((b[0] + b[2]) / 2 - (cb[0] + cb[2]) / 2) < 12 * ch]
            if near:
                xs = [cb[0], cb[2]] + [v for b in near for v in (b[0], b[2])]
                ys = [cb[1], cb[3]] + [v for b in near for v in (b[1], b[3])]
                m = 1.2 * ch
                return (int(max(0, min(xs) - m)), int(max(0, min(ys) - m + y0)),
                        int(min(W, max(xs) + m)), int(min(H, max(ys) + m + y0)))
    return None


def locate(video: Path, tries: int = 16):
    cap = cv2.VideoCapture(str(video))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    boxes = []
    for f in np.linspace(0, max(0, n - 1), tries + 2)[1:-1].astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
        ok, img = cap.read()
        if ok:
            b = _find_board(img)
            if b:
                boxes.append(b)
    if len(boxes) < max(3, tries // 4):
        return None
    B = np.array(boxes)
    med = np.median(B, axis=0)
    close = B[np.abs(B - med).max(1) < 40]
    if len(close) < 3:
        return None
    return tuple(int(v) for v in np.r_[close[:, :2].min(0), close[:, 2:].max(0)])


def _patch_color(img: np.ndarray, b) -> np.ndarray | None:
    """Color del recuadro detrás de una abreviatura: mediana de los píxeles que no son el texto (claro)."""
    x0, y0, x1, y1 = (int(v) for v in b)
    p = img[max(0, y0):y1, max(0, x0):x1]
    if p.size == 0:
        return None
    hsv = cv2.cvtColor(p, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    bgr = p.reshape(-1, 3)
    bg = bgr[~((hsv[:, 2] > 180) & (hsv[:, 1] < 70))]
    return np.median(bg, axis=0) if len(bg) > 10 else None


def read_board(img: np.ndarray, roi) -> dict:
    x0, y0, x1, y1 = roi
    crop = img[y0:y1, x0:x1]
    big = cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    toks = [(t, c, tuple(v / 3 for v in b)) for t, c, b in ocr(big)]
    res: dict = {}
    for t, c, b in toks:
        m = CLOCK.search(t)
        if m and int(m.group(2)) < 60:
            res["clock"] = int(m.group(1)) * 60 + int(m.group(2))
            res["clock_box"] = b
    # abreviaturas y números en orden de izquierda a derecha (pueden venir juntos: "ARS 1•1 CHE")
    words = []
    for t, c, b in toks:
        if CLOCK.search(t):
            continue
        parts = t.replace("-", " ").split()
        if not parts:
            continue
        w = (b[2] - b[0]) / max(1, len(t))
        pos = 0
        for p in parts:
            i = t.find(p, pos); pos = i + len(p)
            words.append((p, (b[0] + i * w, b[1], b[0] + (i + len(p)) * w, b[3])))
    abbr = [(m.group(1), bb) for p, bb in words for m in [ABBR.fullmatch(p.strip("•.·,"))] if m]
    if len(abbr) >= 2:
        abbr.sort(key=lambda a: a[1][0])
        (la, lb), (ra, rb) = abbr[0], abbr[-1]
        res["teams"] = (la, ra)
        res["team_boxes"] = (lb, rb)
        # números entre las dos abreviaturas y a su misma altura (los anuncios de la grada quedan fuera)
        y_lo, y_hi = min(lb[1], rb[1]) - 4, max(lb[3], rb[3]) + 4
        sc = _parse_score([p for p, bb in words if lb[2] - 2 <= (bb[0] + bb[2]) / 2 <= rb[0] + 2
                           and y_lo <= (bb[1] + bb[3]) / 2 <= y_hi])
        if sc is not None:
            res["score"] = sc
        ca, cb_ = _patch_color(crop, lb), _patch_color(crop, rb)
        if ca is not None and cb_ is not None:
            res["colors"] = (ca.tolist(), cb_.tolist())
    return res


def _parse_score(texts: list[str]) -> tuple[int, int] | None:
    """Dos números (o tres: el logotipo de la competición entre ellos se lee como un carácter más). Una "O" solo vale
    como cero en textos cortos (en un anuncio, "OVER" no es un 0)."""
    digits = ""
    for t in texts:
        t = t.strip()
        if len(t) <= 3:                                          # el modo «Fast» lee el 1 como «i», «l» o «|»
            t = t.replace("i", "1").replace("l", "1").replace("|", "1").replace("I", "1")
        t = t.upper()
        if len(t) <= 3:
            t = t.replace("O", "0")
        digits += "".join(ch for ch in t if ch.isdigit())
    if len(digits) == 2:
        return int(digits[0]), int(digits[1])
    if len(digits) == 3:
        return int(digits[0]), int(digits[2])
    return None


def _lab_ab(bgr) -> np.ndarray:
    lab = cv2.cvtColor(np.uint8([[np.clip(bgr, 0, 255)]]), cv2.COLOR_BGR2LAB)[0, 0].astype(float)
    return lab


def _hex_bgr(h: str) -> np.ndarray:
    h = h.lstrip("#")
    return np.array([int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16)], float)


# Color principal de la primera equipación (conocimiento público) por abreviatura habitual en los marcadores. Solo se usa
# si los recuadros del marcador no tienen el color de los equipos (todos iguales, como el morado de la Premier League):
# basta con que un equipo vista claramente su color para saber qué lado es cada uno.
CLUB_COLORS = {
    "ARS": "#ef0107", "AVL": "#670e36", "BOU": "#da291c", "BRE": "#e30613", "BHA": "#0057b8", "BUR": "#6c1d45",
    "CHE": "#034694", "CRY": "#1b458f", "EVE": "#003399", "FUL": "#ffffff", "IPS": "#0044a9", "LEE": "#ffffff",
    "LEI": "#003090", "LIV": "#c8102e", "LUT": "#f78f1e", "MCI": "#6cabdd", "MUN": "#da291c", "NEW": "#241f20",
    "NFO": "#dd0000", "SHU": "#ee2737", "SOU": "#d71920", "SUN": "#eb172b", "TOT": "#ffffff", "WHU": "#7a263a",
    "WOL": "#fdb913",
}


def _side(left_bgr, right_bgr, kit_colors: dict):
    """('A' o 'B' para el lado izquierdo, confianza 0..1) comparando dos colores con las equipaciones."""
    la, ra = _lab_ab(left_bgr), _lab_ab(right_bgr)
    ka, kb = _lab_ab(_hex_bgr(kit_colors["A"])), _lab_ab(_hex_bgr(kit_colors["B"]))
    d = lambda u, v: float(np.linalg.norm((u - v)[1:]) + 0.3 * abs(u[0] - v[0]))   # color pesa más que la luz
    straight, crossed = d(la, ka) + d(ra, kb), d(la, kb) + d(ra, ka)
    return ("A" if straight <= crossed else "B"), round(abs(straight - crossed) / max(1.0, straight + crossed), 2)


def analyse(video: Path, fps: float, kit_colors: dict | None = None, step_s: float = STEP_S) -> dict:
    try:
        _vision()
    except Exception as e:  # noqa: BLE001
        return dict(available=False, reason=f"OCR no disponible: {e}"[:200])
    roi = locate(video)
    if roi is None:
        return dict(available=False, reason="no hay marcador en pantalla")
    cap = cv2.VideoCapture(str(video))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, int(round(step_s * fps)))
    reads = []
    for f in range(n):
        if f % step:
            if not cap.grab():
                break
            continue
        ok, img = cap.read()
        if not ok:
            break
        r = read_board(img, roi)
        if r:
            r["frame"] = f
            reads.append(r)
    out: dict = dict(available=True, roi=list(roi), reads=len(reads), samples=n // step)
    # equipos: abreviatura más leída de cada lado
    L = Counter(r["teams"][0] for r in reads if "teams" in r)
    R = Counter(r["teams"][1] for r in reads if "teams" in r)
    if L and R:
        out["abbr"] = [L.most_common(1)[0][0], R.most_common(1)[0][0]]
    # reloj: desfase (partido − vídeo) por tramos
    pts = [(r["frame"] / fps, r["clock"]) for r in reads if "clock" in r]
    segs = []
    for t, c in pts:
        off = c - t
        if segs and abs(off - segs[-1]["offset"]) <= 3:
            s = segs[-1]; s["to_s"] = round(t, 1); s["n"] += 1
            s["_offs"].append(off); s["offset"] = float(np.median(s["_offs"]))
        else:
            segs.append(dict(from_s=round(t, 1), to_s=round(t, 1), offset=float(off), n=1, _offs=[off]))
    segs = [dict((k, v) for k, v in s.items() if k != "_offs") for s in segs if s["n"] >= 3]
    for s in segs:
        s["offset"] = round(s["offset"], 1)
    out["clock"] = segs
    # resultado: cambios confirmados por dos lecturas seguidas iguales
    sc = [(r["frame"], r["score"]) for r in reads if "score" in r and (not out.get("abbr") or r.get("teams") == tuple(out["abbr"]))]
    timeline, cur, pend = [], None, None
    for i, (f, s) in enumerate(sc):
        if cur is None:                                   # resultado inicial: tres lecturas seguidas iguales
            if i + 2 < len(sc) and sc[i + 1][1] == s and sc[i + 2][1] == s:
                cur = s; timeline.append(dict(frame=int(f), t=round(f / fps, 1), score=list(s)))
            continue
        if s != cur:
            if pend and pend[1] == s:
                # cambio confirmado: el primer instante con el nuevo resultado es el de la lectura pendiente
                if sum(s) == sum(cur) + 1 and all(a >= b for a, b in zip(s, cur)):
                    timeline.append(dict(frame=int(pend[0]), t=round(pend[0] / fps, 1), score=list(s),
                                         last_old_frame=int(pend[2])))
                    cur = s
                pend = None
            else:
                pend = (f, s, sc[i - 1][0])
        else:
            pend = None
    out["score"] = timeline
    # equipos A/B: color del recuadro de cada abreviatura frente a las equipaciones
    cols = [r["colors"] for r in reads if "colors" in r]
    if cols and kit_colors and {"A", "B"} <= set(kit_colors):
        lc, rc = np.median([c[0] for c in cols], axis=0), np.median([c[1] for c in cols], axis=0)
        out["board_colors"] = ["#%02x%02x%02x" % tuple(int(v) for v in c[::-1]) for c in (lc, rc)]
        out["left_is"], out["side_confidence"] = _side(lc, rc, kit_colors)
        out["side_source"] = "marcador"
        ab = out.get("abbr") or []
        if out["side_confidence"] < SIDE_MIN and len(ab) == 2 and all(a in CLUB_COLORS for a in ab):
            li, cf = _side(_hex_bgr(CLUB_COLORS[ab[0]]), _hex_bgr(CLUB_COLORS[ab[1]]), kit_colors)
            if cf >= SIDE_MIN:
                out["left_is"], out["side_confidence"], out["side_source"] = li, cf, "colores_club"
        if out["side_confidence"] < SIDE_MIN:
            out["left_is"] = None                         # no se sabe qué lado es cada equipo: mejor no adivinar
    # goles según el marcador (equipo A/B si se sabe qué lado es cada uno)
    goals = []
    for prev, nxt in zip(timeline, timeline[1:]):
        side = 0 if nxt["score"][0] > prev["score"][0] else 1
        team = None
        if out.get("left_is"):
            team = out["left_is"] if side == 0 else ("B" if out["left_is"] == "A" else "A")
        goals.append(dict(side=side, team=team, shown_frame=nxt["frame"], last_old_frame=nxt.get("last_old_frame"),
                          score=nxt["score"]))
    out["goals"] = goals
    return out


def match_clock(t_s: float, sb: dict) -> float | None:
    """Segundos del reloj del partido para un instante del vídeo (tramo de reloj más cercano)."""
    segs = sb.get("clock") or []
    if not segs:
        return None
    best = min(segs, key=lambda s: 0 if s["from_s"] - 30 <= t_s <= s["to_s"] + 30 else
               min(abs(t_s - s["from_s"]), abs(t_s - s["to_s"])))
    return t_s + best["offset"]
