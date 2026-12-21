"""Segundo lector de dorsales: Molmo3 (Ollama, en este ordenador) desempata las ventanas que el lector propio
(tools/read_numbers.py) dejó sin número porque sus lecturas se contradicen.

Lee en los mismos fotogramas, con un recorte ceñido al recuadro (que no se cuele el dorsal de otro jugador), y aplica
la misma regla de acuerdo (analytics/shirtnum.desempatar). Solo se usa si Ollama responde y tiene el modelo: nada sale
del ordenador. Bitácora C36: 25 de 26 iguales en casos firmes; en conflictos, bien cuando el recorte solo tiene a
ese jugador.

Uso: python tools/desempate_molmo.py <id> [--budget-min 10] [--dry]
"""
from __future__ import annotations

import argparse
import base64
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analytics.shirtnum import desempatar  # noqa: E402

HOST = "http://localhost:11434"
MODEL = "molmo3:8b"
PROMPT = ("Look at the football player in this image. What number is printed on his shirt? Reply with only the "
          "number, or NONE if no number is readable.")


def disponible(host: str = HOST, model: str = MODEL) -> bool:
    """¿Ollama responde en este ordenador y tiene el modelo? (1 s como mucho: si no, se sigue sin desempate)."""
    try:
        with urllib.request.urlopen(f"{host}/api/tags", timeout=1) as r:
            return any(m.get("name") == model for m in json.load(r).get("models", []))
    except Exception:
        return False


def leer(jpg: bytes, host: str = HOST, model: str = MODEL) -> int | None:
    body = json.dumps({"model": model, "prompt": PROMPT, "images": [base64.b64encode(jpg).decode()],
                       "stream": False, "options": {"temperature": 0}}).encode()
    req = urllib.request.Request(f"{host}/api/generate", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        t = json.load(r).get("response", "").strip().lower()
    m = re.search(r"\b(\d{1,2})\b", t)
    return int(m.group(1)) if m and "none" not in t else None


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("clip"); p.add_argument("--budget-min", type=float, default=10.0)
    p.add_argument("--dry", action="store_true", help="no escribir numbers.json; solo decir qué cambiaría")
    p.add_argument("--host", default=HOST); p.add_argument("--model", default=MODEL)
    a = p.parse_args()
    if not disponible(a.host, a.model):
        print(f"hecho: sin desempate ({a.model} no está en Ollama)"); return 0
    import cv2  # noqa: E402
    d = json.loads((ROOT / "web" / "data" / f"{a.clip}.json").read_text())
    out_p = ROOT / "output" / a.clip / "numbers.json"
    cache = json.loads(out_p.read_text()) if out_p.exists() else {}
    idx = {int(t["track_id"]): i for i, t in enumerate(d["tracks"])}
    casos = [(k, v) for k, v in cache.items()
             if v.get("num") is None and "segundo" not in v and sum(x is not None for x in v.get("reads") or []) >= 2]
    vp = Path(d["meta"].get("video_path") or "")
    vp = vp if vp.is_absolute() else ROOT / vp
    if not vp.exists():
        vp = ROOT / "web" / "data" / f"{a.clip}.mp4"
    cap = cv2.VideoCapture(str(vp)); t0 = time.time(); hechos = puestos = 0
    for k, v in casos:
        if time.time() - t0 > a.budget_min * 60:
            print(f"presupuesto agotado: {hechos} de {len(casos)}", flush=True); break
        ti = idx.get(int(v["tid"]), -int(v["tid"]) - 1)
        segundo = []
        for f in v["fr"]:
            b = next((b for b in d["boxes"][f] if b[0] == ti), None) if f < len(d["boxes"]) else None
            cap.set(cv2.CAP_PROP_POS_FRAMES, f); ok, img = cap.read()
            if b is None or not ok:
                segundo.append(None); continue
            x1, y1, x2, y2 = [int(z) for z in b[1:5]]; m = int(0.05 * max(x2 - x1, y2 - y1))
            c = img[max(0, y1 - m): y2 + m, max(0, x1 - m): x2 + m]
            c = cv2.resize(c, None, fx=448 / max(1, c.shape[0]), fy=448 / max(1, c.shape[0]), interpolation=cv2.INTER_CUBIC)
            segundo.append(leer(cv2.imencode(".jpg", c, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes(), a.host, a.model))
        hechos += 1
        r = desempatar(v, segundo)
        v["segundo"] = segundo                       # también sin acuerdo: no se vuelve a preguntar
        if r:
            v.update(r); puestos += 1
        print(f"{hechos}/{len(casos)} · {k}: propio {v['reads']} · molmo3 {segundo} → {r and r['num']}", flush=True)
    if not a.dry:
        out_p.write_text(json.dumps(cache))
    print(f"hecho: {puestos} dorsales desempatados de {hechos} ventanas dudosas · {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
