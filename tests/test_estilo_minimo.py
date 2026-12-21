"""Dominio territorial, entradas y presión solo con la mitad del tiempo asignado, con la misma regla en la web y en Python."""
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analytics import posesion  # noqa: E402

CASOS = [(0.01, False), (0.4999, False), (0.5, False), (0.9, False), (0.9, True)]


def test_misma_regla_en_la_web_y_en_python():
    js = (ROOT / "web/assets/common.js").read_text()
    trozo = re.search(r"const STYLE_MIN.*?;\nconst styleShown.*?;\n", js, re.S).group(0)
    sale = subprocess.run(["node", "-e", trozo + f"console.log(JSON.stringify({json.dumps(CASOS)}.map(([s, d]) => styleShown(s, d))))"],
                          capture_output=True, text=True, check=True).stdout
    mio = [posesion.estilo(dict(possession_share=s, teams_doubtful=d)) for s, d in CASOS]
    assert json.loads(sale) == mio == [False, False, True, True, False]


def test_las_dos_paginas_la_aplican():
    for f in ("partido.js", "informe.js"):
        s = (ROOT / "web/assets" / f).read_text()
        assert "styleShown(" in s and "styleNote(" in s, f


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
    print("estilo con la mitad del tiempo: OK")
