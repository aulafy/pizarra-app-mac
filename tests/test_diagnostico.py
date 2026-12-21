"""El diagnóstico ayuda y no lleva nombres ni rutas personales."""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analytics.diagnostico import texto  # noqa: E402

MS = [dict(id="p1", status="error", error="No se abre ~/Vídeos/Rayo final.mp4", title="Rayo – Getafe", venue="Campo Sur", filename="Rayo final.mp4", seconds=600,
           teams={"A": {"name": "Rayo", "color": "#ffffff"}, "B": {"name": "CD Getafe", "color": "#000000"}}, players={"A7": "Iñaki Pérez"}, roster={"A": {"7": "Iñaki Pérez"}}),
      dict(id="p2", status="ready", title="Otro"), dict(id="d", demo=True, status="ready")]


def test_sin_datos_personales_y_con_lo_que_hace_falta():
    with tempfile.TemporaryDirectory() as t:
        (Path(t) / "output").mkdir()
        (Path(t) / "output/p1.log").write_text("procesando: 1%\rprocesando: 50%\n" + f"abriendo {Path.home()}/x de rayo para IÑAKI PÉREZ, ana@club.es\nRuntimeError: memoria\n")
        s = texto(Path(t), MS, "1.2.3", "pública", dict(items=[dict(id="detector", ok=True), dict(id="campo", ok=False)]))
    for malo in ("Rayo", "rayo", "Getafe", "Iñaki", "IÑAKI", "pepa", str(Path.home()), "ana@", "Campo Sur", "1%\r"):
        assert malo not in s, malo
    for bueno in ("Pizarra 1.2.3 (pública)", "campo NO", "1 error, 1 ready", "Fallo en p1", "RuntimeError: memoria", "procesando: 50%", "Disco libre"):
        assert bueno in s, bueno


def test_sin_partidos():
    with tempfile.TemporaryDirectory() as t:
        assert "Ningún partido con fallos" in texto(Path(t), [], "1", "completa", dict(items=[]))


if __name__ == "__main__":
    test_sin_datos_personales_y_con_lo_que_hace_falta(); test_sin_partidos()
    print("diagnóstico: OK")
