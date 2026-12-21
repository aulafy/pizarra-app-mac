"""Resumen en vídeo (P-08): qué jugadas entran y cuánto dura, sin montar el vídeo."""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import resumen_auto as R  # noqa: E402


def _salida(d: Path, shots=(), phases=(), moments=()):
    (d / "shots.json").write_text(json.dumps({"shots": list(shots)}))
    (d / "phases.json").write_text(json.dumps({"phases": list(phases)}))
    (d / "moments.json").write_text(json.dumps({"moments": list(moments)}))


def test_sin_jugadas_no_rellena():
    with tempfile.TemporaryDirectory() as t:
        d = Path(t); _salida(d)
        assert R.jugadas(d, 25, tactico=False, jugador=None) == []


def test_el_gol_va_primero_y_no_pasa_de_la_duracion():
    with tempfile.TemporaryDirectory() as t:
        d = Path(t)
        _salida(d, shots=[{"t": 100, "outcome": "gol", "team": "A"}, {"t": 300, "outcome": "fuera", "team": "B"},
                          {"t": 500, "outcome": "a_puerta", "team": "A"}],
                phases=[{"type": "llegada_area", "start": 25 * 700, "end": 25 * 704, "team": "B"}])
        J = R.unir(R.jugadas(d, 25, tactico=False, jugador=None))
        sel = R.elegir(J, duracion=20, fin=900)
        assert [j["tipo"] for j in sel] == ["gol", "a_puerta"]          # 9 s cada una: la tercera no cabe
        assert sum(j["t1"] - j["t0"] for j in sel) <= 20


def test_ventanas_solapadas_se_unen_con_el_tipo_de_la_mejor():
    J = R.unir([dict(t0=10, t1=20, puntos=3, tipo="llegada_area", equipo="A", t=10),
                dict(t0=15, t1=25, puntos=10, tipo="gol", equipo="A", t=18)])
    assert len(J) == 1 and J[0]["tipo"] == "gol" and (J[0]["t0"], J[0]["t1"]) == (10, 25)


def test_jugadas_al_borde_del_video_se_recortan():
    sel = R.elegir([dict(t0=-4, t1=3, puntos=10, tipo="gol", equipo="A", t=0),
                    dict(t0=895, t1=905, puntos=6, tipo="a_puerta", equipo="B", t=899)], duracion=60, fin=900)
    assert (sel[0]["t0"], sel[-1]["t1"]) == (0.0, 900)


def test_monta_un_video_con_las_jugadas_elegidas():
    import shutil
    import subprocess
    from analytics.media import ffmpeg_exe
    ff = shutil.which("ffmpeg") or ffmpeg_exe()
    if not Path(R.FUENTE).exists() or not shutil.which(ff):
        return                                                    # sin ffmpeg o sin la fuente del rótulo
    with tempfile.TemporaryDirectory() as t:
        d = Path(t); v = d / "partido.mp4"; out = d / "resumen.mp4"
        subprocess.run([ff, "-v", "error", "-f", "lavfi", "-i", "testsrc=size=320x180:rate=10", "-f", "lavfi",
                        "-i", "sine=frequency=440", "-t", "12", "-pix_fmt", "yuv420p", "-c:a", "aac", str(v)], check=True)
        sel = [dict(t0=1, t1=3.5, tipo="gol", equipo="A", t=2), dict(t0=7, t1=9, tipo="raro_nuevo", equipo="B", t=8)]
        R.montar(v, sel, out, 10, {"A": "Rayo"})
        info = subprocess.run([ff, "-hide_banner", "-i", str(out)], capture_output=True, text=True).stderr
        h, m, s = info.split("Duration: ")[1].split(",")[0].split(":")
        assert abs(float(s) - 4.5) < 0.6, info                 # 2,5 s + 2 s
        assert "Audio:" in info and "Video:" in info
