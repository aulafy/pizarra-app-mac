"""El aviso de plano demasiado cercano sale antes de analizar, y nunca con un vídeo útil."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analytics import encuadre as E  # noqa: E402


def medir(cuenta, frames=15000, leer=lambda f: f):
    vistos = []
    r = E.previo(lambda f: (vistos.append(f), leer(f))[1], cuenta if callable(cuenta) else lambda im: cuenta, frames)
    return r, vistos


def test_reparte_las_muestras_por_todo_el_video():
    n, v = medir(14)
    assert n == 14 and len(v) == E.MUESTRAS and v[0] < 400 and v[-1] > 14600 and v == sorted(v)
    assert len(medir(14, frames=20)[1]) == 20              # vídeo muy corto: cada fotograma una vez


def test_si_no_se_puede_leer_no_dice_nada():
    n, _ = medir(2, leer=lambda f: None)
    assert n is None and not E.insuficiente(n, 11)


def test_un_tercio_de_planos_cercanos_no_para_una_retransmision():
    n, _ = medir(lambda f: 1 if f % 3 == 0 else 20)
    assert not E.insuficiente(n, 11)


def test_separa_los_videos_medidos():
    # (personas a la vista, jugadores por equipo) medidos el 16-12-2026 con 40 fotogramas
    assert all(E.insuficiente(n, j) for n, j in ((5, 8), (1.5, 11)))
    assert not any(E.insuficiente(n, j) for n, j in ((9, 11), (12, 8), (14, 11), (16, 11), (17, 11), (24, 11), (30, 11), (9, 5), (5, 5)))


def test_analyze_y_servidor_hablan_el_mismo_codigo():
    a, s = (ROOT / "analyze.py").read_text(), (ROOT / "serve.py").read_text()
    assert "sys.exit(4)" in a and "if code == 4:" in s and "FRAMING_CLOSE: " in a and "FRAMING_CLOSE: " in s
    assert '"--comprobar-encuadre"' in a and '"--comprobar-encuadre"' in s


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
    print("encuadre: OK")
