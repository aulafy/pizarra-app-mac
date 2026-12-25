"""Ningún programa usa un nombre que no existe: en Python eso solo falla al llegar a esa línea, a veces tras una hora de análisis."""
import ast
import builtins
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SIEMPRE = set(dir(builtins)) | {"__file__", "__name__", "__doc__", "__package__", "__spec__"}


def sin_definir(codigo: str) -> list[tuple[int, str]]:
    """[(línea, nombre)] de lo que se lee y no se define en ningún sitio del archivo."""
    nodos = list(ast.walk(ast.parse(codigo)))
    hay = set(SIEMPRE)
    for n in nodos:
        if isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Load):
            hay.add(n.id)
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            hay.add(n.name)
        elif isinstance(n, ast.arg):
            hay.add(n.arg)
        elif isinstance(n, ast.alias):
            if n.name == "*":
                return []                                 # no se puede saber qué trae
            hay.add((n.asname or n.name).split(".")[0])
        elif isinstance(n, ast.ExceptHandler) and n.name:
            hay.add(n.name)
        elif isinstance(n, (ast.MatchAs, ast.MatchStar)) and n.name:
            hay.add(n.name)
        elif isinstance(n, ast.MatchMapping) and n.rest:
            hay.add(n.rest)
    return sorted({(n.lineno, n.id) for n in nodos if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id not in hay})


class Nombres(unittest.TestCase):
    def test_detecta(self):
        self.assertEqual(sin_definir("a = 1\nprint(a + dk)\n"), [(2, "dk")])
        self.assertEqual(sin_definir("import os.path as p\ndef f(x, *y):\n    return [p, x, y, z] and [z for z in y]\n"), [])

    def test_programas(self):
        mal = []
        for f in sorted([*ROOT.glob("*.py"), *(f for d in ("analytics", "tools", "desktop", "windows") for f in (ROOT / d).rglob("*.py"))]):
            mal += [f"{f.relative_to(ROOT)}:{n} {x}" for n, x in sin_definir(f.read_text(encoding="utf-8"))]
        self.assertEqual(mal, [])


if __name__ == "__main__":
    unittest.main()
