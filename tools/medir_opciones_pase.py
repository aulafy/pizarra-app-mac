"""¿Acierta el motor de opciones de pase? Con los partidos ya analizados: la probabilidad de llegar que da al pase que
se hizo debería ser alta en los pases completados y baja en los que acabaron en pérdida.

Para medir sin calibrar, pon CAL_A=1 y CAL_B=0 en analytics/opciones_pase.py.
Mide el AUC (probabilidad de que un pase completado tenga más P(llega) que una pérdida; 0,5 = azar) y la
calibración por tramos (de los pases con P en 0,8-1, ¿cuántos llegaron?).
Uso: .venv/bin/python tools/medir_opciones_pase.py [carpeta output] [--min-rivales N]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analytics import opciones_pase as OP  # noqa: E402
from analytics.profile import from_meta  # noqa: E402


def partido(d: Path) -> list[dict]:
    ev = pd.read_csv(d / "events.csv")
    if "release_s" not in ev:
        return []
    meta = json.loads((d / "meta.json").read_text())
    return OP.analizar(ev, pd.read_csv(d / "tracks.csv"), pd.read_csv(d / "ball.csv"), meta["fps"], from_meta(meta))


def auc(pos: list[float], neg: list[float]) -> float:
    if not pos or not neg:
        return float("nan")
    return sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    base = Path(args[0]) if args else ROOT / "output"
    min_riv = int(sys.argv[sys.argv.index("--min-rivales") + 1]) if "--min-rivales" in sys.argv else 0
    filas = []
    for d in sorted(x for x in base.glob("p2*") if "_demo" not in x.name):
        if (d / "events.csv").exists() and (d / "tracks.csv").exists() and (d / "meta.json").exists():
            try:
                f = partido(d)
            except Exception as e:  # noqa: BLE001
                print(f"{d.name}: no se pudo ({e})"); continue
            print(f"{d.name}: {sum(r['tipo'] == 'pass' for r in f)} pases, {sum(r['tipo'] == 'turnover' for r in f)} pérdidas")
            filas += f
    filas = [r for r in filas if r["vistos"]["rivales"] >= min_riv]
    pos = [r["p_elegida"] for r in filas if r["tipo"] == "pass"]
    neg = [r["p_elegida"] for r in filas if r["tipo"] == "turnover"]
    print(f"\nTotal: {len(pos)} pases completados y {len(neg)} pérdidas (con ≥ {min_riv} rivales a la vista)")
    print(f"AUC P(llega): {auc(pos, neg):.3f}  (0,5 = azar; 1 = separa perfecto)")
    print("Calibración (P del motor → cuántos llegaron de verdad):")
    for lo, hi in [(0, .2), (.2, .4), (.4, .6), (.6, .8), (.8, 1.01)]:
        g = [r for r in filas if lo <= r["p_elegida"] < hi]
        if g:
            ok = sum(r["tipo"] == "pass" for r in g)
            print(f"  P {lo:.1f}-{min(hi, 1):.1f}: {ok}/{len(g)} llegaron ({100 * ok / len(g):.0f} %)")
    con = [r for r in filas if r["tipo"] == "pass" and r["mejor"] and r["valor_elegida"] is not None]
    if con:
        print(f"Pases en los que se eligió la opción de más valor: {sum(r['mejor']['a'] == r['a'] for r in con)}/{len(con)}")
    vis = [r["vistos"]["rivales"] for r in filas]
    if vis:
        print(f"Rivales a la vista al soltar el balón: mediana {sorted(vis)[len(vis) // 2]}, mínimo {min(vis)}, máximo {max(vis)}")


if __name__ == "__main__":
    main()
