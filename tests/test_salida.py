"""El servidor se entera de cada fase del análisis cuando empieza, no cuando se junta bastante texto."""
import io
import subprocess
import sys
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import serve as S  # noqa: E402


def lanza(codigo: str) -> subprocess.Popen:
    return subprocess.Popen([sys.executable, "-c", codigo], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)


class Salida(unittest.TestCase):
    def test_llega_al_momento(self):
        """Un aviso corto antes de una fase callada se lee enseguida."""
        p, log = lanza("import time; print('PASO: Uniendo', flush=True); time.sleep(60)"), io.StringIO()
        try:
            t0 = time.time()
            self.assertEqual(next(S._salida(p, log)), "PASO: Uniendo\n")
            self.assertLess(time.time() - t0, 30)
            self.assertEqual(log.getvalue(), "PASO: Uniendo\n")
        finally:
            p.kill(); p.wait(); p.stdout.close()

    def test_no_pierde_nada(self):
        """Tildes partidas entre dos lecturas, saltos de línea y barras de progreso, y mucho texto seguido."""
        p = lanza("import sys, time; w = sys.stdout.buffer\n"
                  "w.write(b'c\\xc3'); w.flush(); time.sleep(.3); w.write(b'\\xa1mara: 5%\\r\\n'); w.write(b'x' * 20000 + b'\\rfin'); w.flush()")
        self.assertEqual("".join(S._salida(p)), "cámara: 5%\n" + "x" * 20000 + "\nfin")
        p.wait(); p.stdout.close()


if __name__ == "__main__":
    unittest.main()
