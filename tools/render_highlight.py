"""Vídeo de una jugada con los datos de Pizarra encima (para enseñar el producto): círculos bajo los pies, nombres
sobre las cabezas, balón, minimapa con dorsales, marcador con el minuto, cartel de gol con los datos oficiales y
rótulos de entrada y salida. Mezcla la pista de comentario si se da.

Uso: .venv/bin/python tools/render_highlight.py <script.json> <narration.wav|-> <salida.mp4>
script.json: clip, start_s, end_s, end_card_s y opcionales goal_at_s (instante del gol en el vídeo), callouts
[{from_s, to_s, name, text}] y title/subtitle.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analytics.webdata import load as load_webdata  # noqa: E402
W, H = 1920, 1080
FONT = "/System/Library/Fonts/Avenir Next.ttc"



def foot_ring(img, cx: int, fy: int, rw: int, rgb) -> None:
    """Círculo bajo los pies con halo que contrasta con el césped (una equipación oscura no se veía)."""
    r, g, b = rgb
    lum = (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255
    halo = (255, 255, 255) if lum < 0.45 else (20, 20, 20)
    cv2.ellipse(img, (cx, fy), (rw, int(rw * 0.33)), 0, -45, 225, halo, 6, cv2.LINE_AA)
    cv2.ellipse(img, (cx, fy), (rw, int(rw * 0.33)), 0, -45, 225, (b, g, r), 3, cv2.LINE_AA)

def font(size, bold=False):
    return ImageFont.truetype(FONT, size, index=2 if bold else 5)   # Avenir Next: 2 Demi Bold, 5 Medium


def hex_rgb(h):
    h = h.lstrip("#"); return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def ink_on(rgb):
    r, g, b = rgb
    return (0, 0, 0) if (0.299 * r + 0.587 * g + 0.114 * b) > 165 else (255, 255, 255)


sc = json.loads(Path(sys.argv[1]).read_text())
narr = sys.argv[2]
dst = sys.argv[3]
clip = sc["clip"]
d = load_webdata(clip, ROOT)
m = next(x for x in json.loads((ROOT / "web" / "data" / "matches.json").read_text()) if x["id"] == clip)
meta = d["meta"]; fps = meta["fps"]; IW, IH = meta["width"], meta["height"]
S = W / IW
team_rgb = {k: hex_rgb(m["teams"][k]["color"]) for k in ("A", "B")}
REF = (250, 204, 21)
tracks = d["tracks"]
f_start, f_end = int(sc["start_s"] * fps), int(sc["end_s"] * fps)
n_card = int(sc.get("end_card_s", 0) * fps)


IDS = json.loads((ROOT / sc["identities"]).read_text()) if sc.get("identities") else None
TEAM_FIX = {int(k): v for k, v in (IDS or {}).get("team_override", {}).items()}


def ident(ti, f):
    """Nombre confirmado del track en ese fotograma (solo con identidades verificadas)."""
    t_ = f / fps - IDS["t0_s"]
    for e in IDS["ids"]:
        if e["track"] == ti and e.get("from", -1e9) <= t_ <= e.get("to", 1e9):
            return e["name"]
    return None


def name_at(t, f, ti=None):
    if IDS is not None:
        return ident(ti if ti is not None else tracks.index(t), f)
    k = f - t["f0"]
    for sg in t.get("pseg") or []:
        if sg[0] <= k <= sg[1]:
            if sc.get("only_confirmed") and not (len(sg) > 3 and sg[3]):
                return None                                # solo nombres confirmados por dorsal
            return sg[2]
    return None


def boxes_at(f):
    """Recuadros del fotograma (los impares, interpolados entre los analizados)."""
    b = d["boxes"][f]
    if b or f % 2 == 0:
        return b
    a, c = d["boxes"][f - 1], d["boxes"][f + 1] if f + 1 < len(d["boxes"]) else []
    ca = {x[0]: x for x in a}
    out = []
    for x in c:
        if x[0] in ca:
            y = ca[x[0]]
            out.append([x[0]] + [(y[i] + x[i]) / 2 for i in range(1, 5)] + list(x[5:]))
    return out


def ball_at(f):
    for g in (f, f - 1, f + 1):
        if 0 <= g < len(d["ball"]) and d["ball"][g]:
            return d["ball"][g]
    return None


def clock_at(f):
    mc = meta.get("match_clock") or {}
    t = f / fps
    if mc.get("ko2_s") is not None and t >= mc["ko2_s"]:
        return 2700 + (t - mc["ko2_s"])
    return t


_poss_team = []
_ca = _cb = 0
for _f, _p in enumerate(d["possession"]):
    if _p is not None and _p >= 0:
        _tm = tracks[_p].get("team")
        _ca += _tm == "A"; _cb += _tm == "B"
    _poss_team.append((_ca, _cb))


def poss_share(f):
    a_, b_ = _poss_team[min(f, len(_poss_team) - 1)]
    return (None, None) if a_ + b_ < 50 else (a_ / (a_ + b_), b_ / (a_ + b_))


goals = [g for g in (d.get("official") or {}).get("goals", []) if g.get("frame") is not None]
goal_at = sc.get("goal_at_s")


def score_at(f):
    s = {"A": 0, "B": 0}
    for g in goals:
        gf = g["frame"]
        if goal_at and abs(g["frame"] / fps - goal_at) < 20:
            gf = goal_at * fps                            # instante visible del gol (el oficial va al segundo)
        if f >= gf:
            s[g["team"]] += 1
    return s


# ---------- minimapa ----------
MW, MH = 420, 272
MX, MY = W - MW - 36, 36
L, PW = meta["profile"]["length"], meta["profile"]["width"]


def mm(x, y):
    return int(MX + 14 + x / L * (MW - 28)), int(MY + 14 + y / PW * (MH - 28))


def dots_at(f):
    n = 0
    for t in tracks:
        k = f - t["f0"]
        if t.get("team") in ("A", "B") and 0 <= k < len(t["x"]) and t["x"][k] is not None:
            n += 1
    return n


_nd = {f: dots_at(f) for f in range(f_start - 15, f_end + 15)}
# el minimapa se desvanece donde no hay posiciones (calibración no fiable): mejor eso que un campo vacío
MM_ALPHA = {f: float(np.clip(np.mean([_nd.get(g, 0) for g in range(f - 12, f + 13)]) / 4.0, 0, 1))
            for f in range(f_start, f_end)}


def draw_minimap(img, f):
    a = MM_ALPHA.get(f, 1.0)
    if a <= 0.02:
        return []
    base = img.copy()
    res = _draw_minimap(img, f)
    if a < 1:
        cv2.addWeighted(img, a, base, 1 - a, 0, img)
    return res if a >= 0.5 else []


def _draw_minimap(img, f):
    ov = img.copy()
    cv2.rectangle(ov, (MX, MY), (MX + MW, MY + MH), (24, 60, 34), -1)
    cv2.addWeighted(ov, 0.82, img, 0.18, 0, img)
    c = (215, 235, 215)
    cv2.rectangle(img, mm(0, 0), mm(L, PW), c, 2, cv2.LINE_AA)
    cv2.line(img, mm(L / 2, 0), mm(L / 2, PW), c, 2, cv2.LINE_AA)
    cx, cy = mm(L / 2, PW / 2)
    cv2.circle(img, (cx, cy), int(9.15 / L * (MW - 28)), c, 2, cv2.LINE_AA)
    for x0 in (0, L):
        sgn = 1 if x0 == 0 else -1
        cv2.rectangle(img, mm(x0, PW / 2 - 20.16), mm(x0 + sgn * 16.5, PW / 2 + 20.16), c, 2, cv2.LINE_AA)
    pts = []
    for t in tracks:
        k = f - t["f0"]
        if t.get("team") not in ("A", "B") or k < 0 or k >= len(t["x"]) or t["x"][k] is None:
            continue
        ti_ = tracks.index(t) if IDS is not None else None
        nm = name_at(t, f, ti_)
        num = nm.split(" ")[0] if nm and nm.split(" ")[0].isdigit() else ""
        pts.append((t["x"][k], t["y"][k], TEAM_FIX.get(ti_, t["team"]) if ti_ is not None else t["team"], num, t.get("role")))
    for x, y, k, num, role in pts:
        p = mm(x, y)
        rgb = team_rgb[k]
        cv2.circle(img, p, 11, rgb[::-1], -1, cv2.LINE_AA)
        cv2.circle(img, p, 11, (255, 255, 255), 1, cv2.LINE_AA)
    b = ball_at(f)
    if b and b[2] is not None:
        cv2.circle(img, mm(b[2], b[3]), 6, (21, 204, 250), -1, cv2.LINE_AA)
        cv2.circle(img, mm(b[2], b[3]), 6, (0, 0, 0), 1, cv2.LINE_AA)
    return [(mm(x, y), num, k) for x, y, k, num, _ in pts]


def rounded(draw, box, r, fill, outline=None, width=0):
    draw.rounded_rectangle(box, r, fill=fill, outline=outline, width=width)


F_LAB, F_NUM, F_SC, F_SCB, F_T1, F_T2, F_SM = font(26, True), font(17, True), font(30), font(34, True), font(108, True), font(40), font(20)
callouts = sc.get("callouts", [])


def frame_overlay(img, f, t_clip):
    # círculos bajo los pies
    poss = d["possession"][f] if f < len(d["possession"]) else -1
    labels = []
    for bx in boxes_at(f):
        ti, x1, y1, x2, y2 = bx[:5]
        x1, y1, x2, y2 = x1 * S, y1 * S, x2 * S, y2 * S
        cx, fy = int((x1 + x2) / 2), int(y2)
        rw = max(10, int((x2 - x1) * 0.62))
        if ti < 0:
            code = TEAM_FIX.get(ti) or (bx[5] if len(bx) > 5 else None)
            rgb = REF if code == "R" else team_rgb.get(code, (210, 210, 210))
            nm = ident(ti, f) if IDS is not None else None
            if nm:                                         # sin posición en el campo, pero identidad confirmada
                foot_ring(img, cx, fy, rw, rgb)
                labels.append((cx, int(y1), nm, rgb, ti == poss))
                continue
            ov = img.copy()
            foot_ring(ov, cx, fy, rw, rgb)
            cv2.addWeighted(ov, 0.7, img, 0.3, 0, img)
            continue
        t = tracks[ti]
        team_ = TEAM_FIX.get(ti, t.get("team"))
        rgb = REF if t.get("role") == "referee" else team_rgb.get(team_, (210, 210, 210))
        foot_ring(img, cx, fy, rw, rgb)
        nm = name_at(t, f, ti)
        if nm:
            labels.append((cx, int(y1), nm, rgb, ti == poss))
    b = ball_at(f)
    if b:
        bx_, by_ = int(b[0] * S), int(b[1] * S)
        cv2.circle(img, (bx_, by_), 11, (21, 204, 250), 3, cv2.LINE_AA)
        tri = np.array([[bx_ - 9, by_ - 30], [bx_ + 9, by_ - 30], [bx_, by_ - 18]], np.int32)
        cv2.fillPoly(img, [tri], (21, 204, 250), cv2.LINE_AA)
    mini = draw_minimap(img, f) if sc.get("minimap", True) else []
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    dr = ImageDraw.Draw(pil, "RGBA")
    # nombres sobre las cabezas (con dato extra si hay un rótulo para ese jugador)
    placed = []                                            # rótulos ya puestos: no se pisan ni se salen de la imagen
    for cx, top, nm, rgb, has_ball in sorted(labels, key=lambda l: -l[1]):
        txt = nm
        for c in callouts:
            if c["name"] == nm and c["from_s"] <= t_clip <= c["to_s"]:
                txt = f"{nm}  ·  {c['text']}"
        tw = dr.textlength(txt, font=F_LAB)
        bw, bh = tw + 22, 38
        x0 = min(max(8, cx - bw / 2), W - 8 - bw)
        y0 = top - bh - 10
        for _ in range(4):
            hit = next((p for p in placed if x0 < p[2] + 4 and x0 + bw > p[0] - 4 and y0 < p[3] + 3 and y0 + bh > p[1] - 3), None)
            if not hit:
                break
            y0 = hit[1] - bh - 4                               # encima del que estorba
        y0 = max(8, y0)
        placed.append((x0, y0, x0 + bw, y0 + bh))
        tip_x = min(max(x0 + 10, cx), x0 + bw - 10)
        if y0 + bh + 8 < top - 6:                              # desplazado hacia arriba: línea hasta la cabeza
            dr.line([(tip_x, y0 + bh), (cx, top - 4)], fill=rgb + (200,), width=2)
        else:
            dr.polygon([(tip_x - 7, y0 + bh), (tip_x + 7, y0 + bh), (tip_x, y0 + bh + 8)], fill=rgb + (235,))
        rounded(dr, (x0, y0, x0 + bw, y0 + bh), 8, rgb + (235,), outline=(255, 255, 255, 255) if has_ball else None,
                width=3 if has_ball else 0)
        dr.text((x0 + 11, y0 + 3), txt, font=F_LAB, fill=ink_on(rgb))
    # dorsales en el minimapa
    for (px, py), num, k in mini:
        if num:
            dr.text((px, py), num, font=F_NUM, fill=ink_on(team_rgb[k]), anchor="mm")
    if sc.get("credit"):                                       # atribución (licencias CC BY)
        dr.text((W - 36, H - 30), sc["credit"], font=F_SM, fill=(255, 255, 255, 200), anchor="rs")
    if sc.get("scoreboard", True) == "names":                  # solo los equipos con su color (sin marcador ni reloj)
        x, y = 36, 36
        na_, nb_ = m["teams"]["A"]["name"], m["teams"]["B"]["name"]
        wa_ = dr.textlength(na_, font=F_SC); wb_ = dr.textlength(nb_, font=F_SC)
        rounded(dr, (x, y, x + 70 + wa_ + wb_ + 60, y + 58), 10, (12, 18, 16, 225))
        dr.rectangle((x + 12, y + 14, x + 20, y + 44), fill=team_rgb["A"])
        dr.text((x + 30, y + 11), na_, font=F_SC, fill=(255, 255, 255))
        dr.rectangle((x + 50 + wa_, y + 14, x + 58 + wa_, y + 44), fill=team_rgb["B"])
        dr.text((x + 68 + wa_, y + 11), nb_, font=F_SC, fill=(255, 255, 255))
        return pil
    # marcador arriba a la izquierda
    s = score_at(f)
    c_ = clock_at(f)
    na, nb = m["teams"]["A"]["name"], m["teams"]["B"]["name"]
    sa, sb = "MCI" if "City" in na else na[:3].upper(), "LIV" if "Liverpool" in nb else nb[:3].upper()
    x, y = 36, 36
    rounded(dr, (x, y, x + 470, y + 62), 10, (12, 18, 16, 225))
    dr.rectangle((x + 12, y + 14, x + 20, y + 48), fill=team_rgb["A"])
    dr.text((x + 30, y + 12), sa, font=F_SCB, fill=(255, 255, 255))
    dr.text((x + 128, y + 12), f"{s['A']} – {s['B']}", font=F_SCB, fill=(255, 255, 255))
    dr.text((x + 228, y + 12), sb, font=F_SCB, fill=(255, 255, 255))
    dr.rectangle((x + 318, y + 14, x + 326, y + 48), fill=team_rgb["B"])
    dr.text((x + 346, y + 13), f"{int(c_ // 60)}:{int(c_ % 60):02d}", font=F_SC, fill=(200, 230, 200))
    # rótulo de producto en la esquina
    if sc.get("branding", True):
        dr.text((W - 36, H - 30), "Internal demo · match footage © its rights holders", font=F_SM, fill=(255, 255, 255, 150), anchor="rs")
        dr.text((36, H - 30), "PIZARRA  ·  live from the broadcast feed", font=F_SM, fill=(255, 255, 255, 190), anchor="ls")
    # posesión del balón acumulada desde el inicio del vídeo (barra bajo el marcador)
    pa, pb = poss_share(f)
    if pa is not None:
        x, y = 36, 106
        rounded(dr, (x, y, x + 470, y + 34), 8, (12, 18, 16, 210))
        wa = int(330 * pa)
        dr.rectangle((x + 70, y + 11, x + 70 + wa, y + 23), fill=team_rgb["A"])
        dr.rectangle((x + 70 + wa, y + 11, x + 400, y + 23), fill=team_rgb["B"])
        dr.text((x + 12, y + 5), f"{round(100 * pa)}%", font=F_SM, fill=(255, 255, 255))
        dr.text((x + 410, y + 5), f"{round(100 * pb)}%", font=F_SM, fill=(255, 255, 255))
    return pil


def title_layer(pil, alpha):
    if alpha <= 0:
        return pil
    ov = Image.new("RGBA", pil.size, (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)
    a = int(255 * alpha)
    dr.rectangle((0, H // 2 - 170, W, H // 2 + 150), fill=(8, 14, 12, int(190 * alpha)))
    dr.text((W // 2 + 50, H // 2 - 60), sc.get("title", "PIZARRA"), font=F_T1, fill=(159, 232, 112, a), anchor="mm")
    if LOGO is not None:
        tw = dr.textlength(sc.get("title", "PIZARRA"), font=F_T1)
        lg = LOGO.resize((110, 110), Image.LANCZOS)
        lg.putalpha(lg.getchannel("A").point(lambda v: int(v * alpha)))
        ov.paste(lg, (int(W // 2 + 50 - tw / 2 - 135), H // 2 - 60 - 55), lg)
    dr.text((W // 2, H // 2 + 60), sc.get("subtitle", "AI match analysis from a single broadcast video"),
            font=F_T2, fill=(255, 255, 255, a), anchor="mm")
    return Image.alpha_composite(pil.convert("RGBA"), ov).convert("RGB")


def goal_layer(pil, t_goal_rel):
    if t_goal_rel is None or t_goal_rel < 0:
        return pil
    g = min(goals, key=lambda g: abs(g["frame"] / fps - goal_at)) if goals and goal_at else None
    if not g:
        return pil
    a = min(1.0, t_goal_rel / 0.3)
    ov = Image.new("RGBA", pil.size, (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)
    y = H - 230
    rgb = team_rgb[g["team"]]
    dr.rounded_rectangle((W // 2 - 520, y, W // 2 + 520, y + 130), 16, fill=(10, 16, 14, int(230 * a)))
    dr.rectangle((W // 2 - 520, y, W // 2 - 506, y + 130), fill=rgb + (int(255 * a),))
    dr.text((W // 2 - 480, y + 18), "GOAL", font=font(56, True), fill=(159, 232, 112, int(255 * a)))
    dr.text((W // 2 - 300, y + 22), f"{g['scorer']}  {g['minute']}", font=font(46, True), fill=(255, 255, 255, int(255 * a)))
    s = score_at(int(goal_at * fps) + 1)
    dr.text((W // 2 - 300, y + 80), sc.get("goal_note", "") or f"{s['A']}–{s['B']}  ·  synced with official match data",
            font=font(26), fill=(210, 230, 210, int(255 * a)))
    return Image.alpha_composite(pil.convert("RGBA"), ov).convert("RGB")


LOGO = Image.open(ROOT / "assets" / "logo512.png").convert("RGBA") if (ROOT / "assets" / "logo512.png").exists() else None


def end_card(i):
    img = Image.new("RGB", (W, H), (10, 16, 14))
    dr = ImageDraw.Draw(img)
    a = min(1.0, i / (0.4 * fps))
    if LOGO is not None:
        lg = LOGO.resize((150, 150), Image.LANCZOS)
        lg.putalpha(lg.getchannel("A").point(lambda v: int(v * a)))
        img.paste(lg, (W // 2 - 75, H // 2 - 360), lg)
    col = lambda c: tuple(int(v * a + 10 * (1 - a)) for v in c)  # noqa: E731
    dr.text((W // 2, H // 2 - 150), "PIZARRA", font=font(120, True), fill=col((159, 232, 112)), anchor="mm")
    for j, line in enumerate(sc.get("end_lines", ["Every player named", "Every run measured", "From one broadcast video"])):
        dr.text((W // 2, H // 2 - 10 + j * 64), line, font=font(46), fill=col((255, 255, 255)), anchor="mm")
    dr.text((W // 2, H - 60), sc.get("end_note", "Internal demo. Match footage © its rights holders; lineups and events: ESPN."),
            font=font(22), fill=col((150, 170, 160)), anchor="mm")
    return img


cap = cv2.VideoCapture(meta["video_path"])
cap.set(cv2.CAP_PROP_POS_FRAMES, f_start)
tmp = Path(dst).with_suffix(".silent.mp4")
enc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                        "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "17", "-pix_fmt", "yuv420p",
                        str(tmp)], stdin=subprocess.PIPE)
for f in range(f_start, f_end):
    ok, img = cap.read()
    if not ok:
        break
    img = cv2.resize(img, (W, H), interpolation=cv2.INTER_CUBIC)
    t_clip = (f - f_start) / fps
    pil = frame_overlay(img, f, t_clip)
    if sc.get("title", "PIZARRA") is not None:
        pil = title_layer(pil, 1.0 if t_clip < 2.4 else max(0.0, 1 - (t_clip - 2.4) / 0.6))
    pil = goal_layer(pil, (t_clip - (goal_at - sc["start_s"])) if goal_at else None)
    enc.stdin.write(np.asarray(pil, np.uint8).tobytes())
for i in range(n_card):
    enc.stdin.write(np.asarray(end_card(i), np.uint8).tobytes())
enc.stdin.close(); enc.wait()
if narr != "-":
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp), "-i", narr, "-map", "0:v", "-map", "1:a",
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", dst], check=True)
    tmp.unlink()
else:
    tmp.rename(dst)
print(dst)
