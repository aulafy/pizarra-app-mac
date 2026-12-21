"""Leer los dorsales de un partido repartiendo el vídeo entre varios Mac (alias ssh con ~/pizarra/vlmw preparado).

Cada trabajador recibe el vídeo, web/data/<id>.json y matches.json, lee su tramo de tiempo con tools/read_numbers.py
(--from/--to, --out propio) y se juntan las lecturas en output/<id>/numbers.json (las ya existentes se conservan).

Uso: .venv/bin/python tools/dorsales_cluster.py <id> [--hosts r1,r2,mini1,mini2] [--budget-min 45]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
W = "pizarra/vlmw"


def sh(host: str, cmd: str, **kw) -> subprocess.CompletedProcess:
    return subprocess.run(["ssh", "-o", "BatchMode=yes", host, cmd], text=True, capture_output=True, **kw)


def trabajar(host: str, mid: str, video: Path, t0: float, t1: float, budget: float) -> dict:
    sh(host, f"mkdir -p ~/{W}/web/data ~/{W}/output/{mid}")
    for src, dst in ((video, f"{W}/web/data/{mid}.mp4"), (ROOT / "web/data" / f"{mid}.json", f"{W}/web/data/"),
                     (ROOT / "web/data/matches.json", f"{W}/web/data/"),
                     (ROOT / "tools/read_numbers.py", f"{W}/tools/"), (ROOT / "analytics/shirtnum.py", f"{W}/analytics/")):
        subprocess.run(["rsync", "-aL", str(src), f"{host}:{dst}"], check=True)
    out = f"output/{mid}/numbers_{int(t0)}_{int(t1)}.json"
    t = time.time()
    r = sh(host, f"cd ~/{W} && venv/bin/python -W ignore tools/read_numbers.py {mid} --from {t0} --to {t1} "
                 f"--budget-min {budget} --out {out} 2>&1 | tail -2")
    got = sh(host, f"cat ~/{W}/{out} 2>/dev/null").stdout
    res = json.loads(got) if got.strip() else {}
    print(f"{host}: {t0:.0f}-{t1:.0f} s · {len(res)} ventanas · {sum(v.get('num') is not None for v in res.values())} "
          f"con dorsal · {time.time() - t:.0f} s · {r.stdout.strip()[-120:]}", flush=True)
    return res


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("mid"); p.add_argument("--hosts", default="r1,r2,mini1,mini2")
    p.add_argument("--budget-min", type=float, default=45)
    a = p.parse_args()
    hosts = [h for h in a.hosts.split(",") if h]
    vivos = [h for h in hosts if sh(h, f"test -x ~/{W}/venv/bin/python && echo ok", timeout=15).stdout.strip() == "ok"]
    if not vivos:
        sys.exit("ningún trabajador disponible")
    d = json.loads((ROOT / "web/data" / f"{a.mid}.json").read_text())
    secs = float(d["meta"]["seconds"])
    video = next(p for p in (ROOT / "web/data" / f"{a.mid}.mp4", ROOT / "uploads" / f"{a.mid}.mp4") if p.exists())
    cortes = [secs * i / len(vivos) for i in range(len(vivos) + 1)]
    print(f"{len(vivos)} trabajadores ({', '.join(vivos)}) para {secs:.0f} s", flush=True)
    with ThreadPoolExecutor(len(vivos)) as ex:
        partes = list(ex.map(lambda i: trabajar(vivos[i], a.mid, video, cortes[i], cortes[i + 1], a.budget_min),
                             range(len(vivos))))
    dst = ROOT / "output" / a.mid / "numbers.json"
    todo = json.loads(dst.read_text()) if dst.exists() else {}
    for pt in partes:
        for k, v in pt.items():
            if k not in todo or (todo[k].get("num") is None and v.get("num") is not None):
                todo[k] = v
    dst.write_text(json.dumps(todo))
    print(f"hecho: {len(todo)} ventanas, {sum(v.get('num') is not None for v in todo.values())} con dorsal")


if __name__ == "__main__":
    main()
