"""F-15: cada botón, imagen y campo de las páginas tiene un nombre que pueda leer un lector de pantalla."""
import re
from pathlib import Path

WEB = Path(__file__).resolve().parents[1] / "web"
DESDE_EL_CODIGO = {"teamsOk"}            # su texto lo pone el script de la página


def _fallos(s: str) -> list[str]:
    out = []
    for m in re.finditer(r"<button\b([^>]*)>(.*?)</button>", s, re.S):
        i = re.search(r'id="([^"]+)"', m.group(1))
        if not re.sub(r"<[^>]+>", "", m.group(2)).strip() and not re.search(r"aria-label|title=", m.group(1)) \
                and not (i and i.group(1) in DESDE_EL_CODIGO):
            out.append(m.group(0)[:80])
    out += [m.group(0)[:80] for m in re.finditer(r"<img\b[^>]*>", s) if "alt=" not in m.group(0)]
    for m in re.finditer(r"<(input|select|textarea)\b([^>]*)>", s):
        a = m.group(2); i = re.search(r'id="([^"]+)"', a)
        if re.search(r'type="hidden"|\bhidden\b|aria-label|title=', a) or (i and f'for="{i.group(1)}"' in s):
            continue
        if s.rfind("<label", 0, m.start()) > s.rfind("</label>", 0, m.start()):
            continue
        out.append(m.group(0)[:80])
    return out


def test_todo_tiene_nombre():
    fallos = {p.name: f for p in sorted(WEB.glob("*.html")) if (f := _fallos(p.read_text()))}
    assert not fallos, fallos
