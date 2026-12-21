"""Todas las pruebas de Pizarra con una orden. Código 1 si algo falla o si un archivo no prueba nada.

Uso: .venv/bin/python tests/pasar.py [texto…]      (con texto, solo los archivos que lo contienen)
Cada archivo va en su proceso. Los que tienen programa propio se lanzan tal cual; en los que solo definen funciones
test_*() o clases unittest se ejecutan todas. No hace falta pytest.
"""
import os
import re
import shutil
import subprocess
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parent


def ejecutar(ruta: str) -> None:
    """Dentro del proceso de cada archivo sin programa propio."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(Path(ruta).stem, ruta)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    funcs = [v for k, v in vars(mod).items() if k.startswith("test_") and callable(v)]
    for f in funcs:
        f()
    casos = unittest.defaultTestLoader.loadTestsFromModule(mod)
    if casos.countTestCases() and not unittest.TextTestRunner(verbosity=0).run(casos).wasSuccessful():
        sys.exit(1)
    n = len(funcs) + casos.countTestCases()
    if not n and not re.search(r"^assert |^\s*(sys\.exit|raise)|^\s+assert ", Path(ruta).read_text(), re.M):
        sys.exit("este archivo no comprueba nada")
    print(f"{n} pruebas" if n else "comprobado al cargar")


def lanzar(t: Path) -> tuple[Path, int, str]:
    propio = "__main__" in t.read_text()
    cmd = [sys.executable, "-W", "ignore", str(t)] if propio else [sys.executable, "-W", "ignore", __file__, "--uno", str(t)]
    r = subprocess.run(cmd, cwd=RAIZ, env=dict(os.environ, PYTHONPATH=f"{RAIZ}:{AQUI}"), capture_output=True, text=True)
    return t, r.returncode, (r.stdout + r.stderr).strip()


if __name__ == "__main__":
    if sys.argv[1:2] == ["--uno"]:
        ejecutar(sys.argv[2]); sys.exit(0)
    filtro = sys.argv[1:]
    lista = [t for t in sorted(AQUI.glob("test_*.py")) if not filtro or any(x in t.name for x in filtro)]
    mal = 0
    with ThreadPoolExecutor(4) as ex:
        for t, code, out in ex.map(lanzar, lista):
            mal += code != 0
            print(("bien  " if code == 0 else "FALLA ") + t.name + ("" if code == 0 else "\n" + "\n".join(out.splitlines()[-8:])))
    if not filtro:
        node = shutil.which("node")
        cjs = [str(p) for p in sorted(AQUI.glob("*.test.cjs"))]
        r = subprocess.run([node, "--test", *cjs], cwd=RAIZ, capture_output=True, text=True) if node else None
        ok = bool(r and r.returncode == 0)
        mal += not ok
        n = re.search(r"pass (\d+)", r.stdout) if r else None
        print(("bien  " if ok else "FALLA ") + f"interfaz: {n.group(1) if n else 0} pruebas" + ("" if ok else "\n" + (r.stdout[-1500:] if r else "falta Node")))
    print(f"\n{len(lista) + (not filtro) - mal} bien, {mal} fallan")
    sys.exit(bool(mal))
