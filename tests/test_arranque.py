"""Tras un cierre de golpe no queda un análisis suelto, y no se abren dos Pizarras con los mismos partidos."""
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import serve  # noqa: E402


def lanzar():
    return subprocess.Popen(["/bin/sh", "-c", "sleep 60 & sleep 60"])


def test_para_el_analisis_que_quedo_suelto():
    with tempfile.TemporaryDirectory() as t:
        serve.TRABAJO = Path(t) / "t.json"
        p = lanzar(); time.sleep(.3)
        arbol = serve._arbol(p.pid)
        assert len(arbol) >= 2
        serve.TRABAJO.write_text(json.dumps(dict(pid=p.pid, nacido=serve._nacido(p.pid))))
        serve.parar_huerfano(); p.wait(5); time.sleep(.2)
        assert not any(serve._nacido(x) for x in arbol) and not serve.TRABAJO.exists()


def test_no_toca_otro_programa_con_el_mismo_numero():
    with tempfile.TemporaryDirectory() as t:
        serve.TRABAJO = Path(t) / "t.json"
        p = lanzar(); time.sleep(.2)
        serve.TRABAJO.write_text(json.dumps(dict(pid=p.pid, nacido="Mon Jan  1 00:00:00 2024")))
        serve.parar_huerfano()
        assert p.poll() is None
        serve._matar(p)
        for malo in ("", "{", "[]", '{"pid": 1}'):
            serve.TRABAJO.write_text(malo); serve.parar_huerfano()


def test_una_sola_por_carpeta():
    with tempfile.TemporaryDirectory() as t:
        (Path(t) / "output").mkdir(); raiz, serve.ROOT = serve.ROOT, Path(t)
        try:
            uno = serve.unica()
            assert uno is not None and serve.unica() is None
            uno.close(); dos = serve.unica(); assert dos is not None; dos.close()
        finally:
            serve.ROOT = raiz


if __name__ == "__main__":
    test_para_el_analisis_que_quedo_suelto(); test_no_toca_otro_programa_con_el_mismo_numero(); test_una_sola_por_carpeta()
    print("arranque: OK")
