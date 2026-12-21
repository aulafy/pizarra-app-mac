"""Tiempo que queda: con historial, sin él y con tramos que no siempre se hacen."""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analytics import tiempos  # noqa: E402
from analytics.tiempos import ORDEN, REF, Cronometro, leer, queda  # noqa: E402

HIST = [dict(video=600, tramos={"transcode": 10, "teams": 60, "analysis": 1200, "Buscando el balón con zoom": 900, "export": 30})]


def test_con_historial_la_estimacion_acierta_de_principio_a_fin():
    real, total = HIST[0]["tramos"], 2200
    pasado = 0
    for k, dur in real.items():
        hechos = {x: real[x] for x in ORDEN[:ORDEN.index(k)] if x in real}
        for f in (0.0, 0.1, 0.5, 0.9):
            est, falta = queda(HIST, 600, hechos, k, f, dur * f), total - pasado - dur * f
            assert abs(est - falta) <= 0.2 * max(falta, 60), (k, f, est, falta)
        pasado += dur


def test_un_partido_el_doble_de_largo_tarda_el_doble():
    uno, dos = (queda(HIST, v, {}, "transcode", 0, 0) for v in (600, 1200))
    assert abs(dos - (2 * uno - 60)) < 1e-6                # todo menos aprender las camisetas, que tarda lo mismo


def test_sin_historial_se_ajusta_a_la_velocidad_de_este_mac():
    lento = queda([], 600, {"transcode": 10, "teams": 60}, "analysis", 0.5, REF["analysis"] * 600 * 0.5 * 2)
    normal = queda([], 600, {"transcode": 10, "teams": 60}, "analysis", 0.5, REF["analysis"] * 600 * 0.5)
    assert abs(lento / normal - 2) < 0.05


def test_lo_que_no_se_conoce_no_se_inventa():
    assert queda(HIST, 600, {}, "Paso nuevo", 0.5, 10) is None and queda(HIST, 0, {}, "analysis", 0.5, 10) is None


def test_se_apunta_y_se_recuerdan_los_ultimos():
    with tempfile.TemporaryDirectory() as t:
        f, ahora = Path(t) / "t.json", [0.0]
        for n in range(7):
            c = Cronometro(f, 100, lambda: ahora[0])
            for k, d in (("transcode", 5), ("analysis", 100 + n), ("export", 2)):
                c.paso(k, 0); ahora[0] += d
            c.fin()
        h = leer(f)
        assert len(h) == tiempos.GUARDAR and h[-1]["tramos"] == {"transcode": 5, "analysis": 106, "export": 2}
        for malo in ("", "{", "{}", "[1]", '[{"video": 0}]', '[{"video": 5}]', "null"):
            f.write_text(malo); assert leer(f) == []


def test_los_pasos_son_los_del_analisis():
    import re
    raiz = Path(__file__).resolve().parents[1]
    import serve
    assert {n for n, *_ in serve.POST_STEPS} | {"transcode", "teams", "analysis", "calibrate", "recompute", "export"} == set(REF)
    avisos = set(re.findall(r'step\("([^"]+)"', (raiz / "analyze.py").read_text()))
    assert avisos <= set(REF), avisos - set(REF)


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
    print("tiempos: OK")
