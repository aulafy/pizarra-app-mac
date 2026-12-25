"""Mientras hay un análisis, el Mac no se duerme; al terminar (o si falla), sí puede."""
import subprocess
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@unittest.skipUnless(sys.platform == "darwin", "solo en Mac")
class Reposo(unittest.TestCase):
    def sujeto(self, pid: int) -> bool:
        """¿Dice el sistema que ese proceso impide el reposo?"""
        r = subprocess.run(["pmset", "-g", "assertions"], capture_output=True, text=True, timeout=10).stdout
        return any(f"pid {pid}(" in x and "PreventUserIdleSystemSleep" in x for x in r.splitlines())

    def test_solo_durante_el_trabajo(self):
        import time
        import serve
        with self.assertRaises(ValueError):
            with serve.despierto() as p:
                for _ in range(50):
                    if self.sujeto(p.pid):
                        break
                    time.sleep(.1)
                self.assertTrue(self.sujeto(p.pid))
                raise ValueError("el análisis falla")
        self.assertIsNotNone(p.poll())
        self.assertFalse(self.sujeto(p.pid))


if __name__ == "__main__":
    unittest.main()
