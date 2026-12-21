"""Dorsales: desempate con un segundo lector (analytics/shirtnum.desempatar, tools/desempate_molmo.py)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analytics.shirtnum import desempatar  # noqa: E402

V = dict(num=None, reads=[None, 8, None, None, 11], fr=[100, 160, 220, 280, 340], f0=90, f1=350, tid=4)


def test_acuerdo_del_segundo_lector_pone_el_numero():
    r = desempatar(V, [8, 8, 8, None, 8])
    assert r["num"] == 8 and r["src"] == "molmo3" and r["segundo"] == [8, 8, 8, None, 8]
    assert (r["s0"], r["s1"]) == (90, 350)               # sin lecturas en contra: hasta los bordes de la ventana


def test_un_cruce_sigue_sin_nombre():
    assert desempatar(V, [8, 8, 5, 5, 5]) is None        # también ve dos jugadores: mejor sin nombre


def test_pocas_lecturas_no_bastan():
    assert desempatar(V, [8, None, None, None, 8]) is None


def test_una_en_contra_con_cuatro_iguales_y_tramo_recortado():
    r = desempatar(V, [8, 8, 8, 8, 3])
    assert r["num"] == 8 and r["s1"] == (280 + 340) // 2  # la lectura en contra corta el tramo a medio camino


def test_no_toca_ventanas_ya_leidas_ni_lecturas_desalineadas():
    assert desempatar(dict(V, num=9), [8, 8, 8, 8, 8]) is None
    assert desempatar(V, [8, 8, 8]) is None


def test_un_numero_que_solo_ve_el_segundo_lector_no_vale():
    # c438, 501:11264-11442: el propio leía 7 y 1; Molmo3 dijo 10 en todos (su respuesta cuando duda)
    assert desempatar(dict(V, reads=[7, 1, None, 7, None]), [10, 10, 10, 10, 10]) is None
