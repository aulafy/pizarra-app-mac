"""Textos en español de la interfaz pública (HTML y JS) para el diccionario de traducción (web/assets/i18n-en.js).

Saca los textos visibles del HTML (nodos y atributos title/placeholder/aria-label) y las cadenas del JavaScript,
partidas por etiquetas HTML como las verá el navegador; las expresiones ${...} pasan a ser huecos {0}, {1}... (el
traductor trata los números igual). Escribe las que aún no tienen traducción.
Uso: .venv/bin/python tools/i18n_extract.py > /tmp/pendientes.json
"""
import json
import re
import sys
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAGES = ["index", "partido", "informe", "calibrar"]
JS = ["common.js", "library.js", "partido.js", "informe.js", "calibrar.js"]
WORD = re.compile(r"[A-Za-zÁÉÍÓÚáéíóúÑñ]{2,}")


def keep(s: str) -> bool:
    s = s.strip()
    if len(s) < 2 or not WORD.search(s):
        return False
    if re.fullmatch(r"[\w.#-]+", s) and not re.search(r"[áéíóúñ]", s) and s.lower() == s and " " not in s:
        return False                                        # identificadores, clases, rutas
    if re.search(r"[{};=]|=>|\(\)|\.js\b|\.json\b|^#|^\.|px\b|rgba?\(", s):
        return False
    return True


class P(HTMLParser):
    def __init__(self):
        super().__init__(); self.out = []; self.skip = 0
    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"): self.skip += 1
        for k, v in attrs:
            if k in ("title", "placeholder", "aria-label") and v and keep(v): self.out.append(v)
    def handle_endtag(self, tag):
        if tag in ("script", "style"): self.skip -= 1
    def handle_data(self, d):
        if not self.skip and keep(d): self.out.append(d)


def norm(s): return re.sub(r"\s+", " ", s).strip()


found = []
for pg in PAGES:
    p = P(); p.feed((ROOT / "web" / f"{pg}.html").read_text()); found += p.out
lit = re.compile(r'`((?:[^`\\]|\\.)*)`|"((?:[^"\\\n]|\\.)*)"|\'((?:[^\'\\\n]|\\.)*)\'', re.S)
for js in JS:
    src = (ROOT / "web" / "assets" / js).read_text()
    src = re.sub(r"^\s*//.*$", "", src, flags=re.M)
    for m in lit.finditer(src):
        s = next(g for g in m.groups() if g is not None)
        # expresiones ${...} (con llaves anidadas) → huecos
        out, depth, i, k = "", 0, 0, 0
        while i < len(s):
            if s.startswith("${", i) and depth == 0:
                depth, i = 1, i + 2
                while i < len(s) and depth:
                    depth += {"{": 1, "}": -1}.get(s[i], 0); i += 1
                out += f"{{{k}}}"; k += 1
            else:
                out += s[i]; i += 1
        for seg in re.split(r"<[^>]*>", out):
            seg = re.sub(r"&[a-z]+;|\\n", " ", seg)
            if keep(seg) and re.search(r"[a-záéíóúñ]{3,}", seg) and not re.fullmatch(r"[\s{}\d·—–:,.%/()]+", seg):
                found.append(seg)
seen, uniq = set(), []
for s in map(norm, found):
    if s not in seen and keep(s):
        seen.add(s); uniq.append(s)
done = {}
f = ROOT / "web" / "assets" / "i18n-en.js"
if f.exists():
    txt = f.read_text(); j = txt[txt.index("{"): txt.rindex("}") + 1]
    done = json.loads(j) if j.strip() != "{}" else {}
json.dump([s for s in uniq if s not in done], sys.stdout, ensure_ascii=False, indent=0)
print(f"\n{len(uniq)} textos, {len([s for s in uniq if s not in done])} sin traducir", file=sys.stderr)
