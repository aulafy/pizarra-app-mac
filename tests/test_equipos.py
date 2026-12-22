"""Equipos recorte a recorte: camisetas al sol y a la sombra, árbitro aparte y seguimientos que saltan a un rival."""
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analytics import equipos  # noqa: E402

FPS = 25
CAMISETA = dict(A=(230, 230, 235), a=(140, 140, 150), B=(40, 40, 200), b=(20, 20, 110), R=(30, 220, 240))   # BGR; minúscula: a la sombra
PANTALON = dict(A=(200, 90, 30), a=(120, 50, 15), B=(30, 30, 30), b=(15, 15, 15), R=(20, 20, 20))


def persona(k, rng):
    r = np.full((60, 26, 3), (50, 120, 70), np.uint8)
    r[9:28, 6:20], r[28:40, 7:19] = CAMISETA[k], PANTALON[k]
    return np.clip(r + rng.normal(0, 9, r.shape), 0, 255).astype(np.uint8)


def partido(quien, n=30):
    """quien: {seguimiento: función del número de recorte → tipo}."""
    rng = np.random.default_rng(3)
    F, T, X, M = [], [], [], []
    for t, de in quien.items():
        for i in range(n):
            x, m = equipos.rasgo(persona(de(i), rng))
            F.append(i * 10); T.append(t); X.append(x); M.append(m)
    m = dict(frame=np.array(F), track=np.array(T), X=np.array(X), lab=np.array(M))
    d = pd.DataFrame([dict(frame=f, track_id=t, cls=2, x1=0, y1=0, x2=26, y2=60, team_vote=0.) for t in quien for f in range(n * 10)])
    return d, m


def once():
    q = {t: (lambda i, t=t: "A" if (i // 7 + t) % 2 else "a") for t in range(1, 11)}
    q |= {t: (lambda i, t=t: "B" if (i // 7 + t) % 2 else "b") for t in range(11, 21)}
    return q | {21: lambda i: "R"}


class Equipos(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        q = once()
        q[30] = lambda i: "A" if i < 15 else "B"             # salta a un rival a los 6 s
        q[31] = lambda i: "B" if i == 12 else "A"            # un recorte malo: no es un cambio
        cls.d, cls.m = partido(q)
        cls.meta = dict(fps=FPS)
        cls.r = equipos.corrige("", cls.d, cls.meta, cls.m)

    def equipo(self, f, t):
        x = self.r[(self.d["track_id"] == t).to_numpy() & (self.r["frame"] == f).to_numpy()]
        return x["team_vote"].iloc[0]

    def test_sol_y_sombra_son_el_mismo_equipo(self):
        a, b = {self.equipo(50, t) for t in range(1, 11)}, {self.equipo(50, t) for t in range(11, 21)}
        self.assertEqual((len(a), len(b)), (1, 1))
        self.assertNotEqual(a, b)

    def test_el_arbitro_no_es_de_ninguno(self):
        self.assertTrue(np.isnan(self.equipo(50, 21)))

    def test_corta_donde_salta_a_un_rival(self):
        self.assertEqual(self.equipo(20, 30), self.equipo(20, 1))
        self.assertEqual(self.equipo(280, 30), self.equipo(280, 11))
        ids = self.r[(self.d["track_id"] == 30).to_numpy()].groupby("track_id")["frame"].min()
        self.assertEqual(len(ids), 2)
        self.assertLessEqual(abs(ids.max() - 150), 10)

    def test_un_recorte_malo_no_corta(self):
        self.assertEqual(self.r[(self.d["track_id"] == 31).to_numpy()]["track_id"].nunique(), 1)
        self.assertEqual(self.meta["team_split"]["cortes"], 1)

    def test_no_pierde_ni_repite_detecciones(self):
        self.assertEqual(len(self.r), len(self.d))
        self.assertFalse(self.r.duplicated(["track_id", "frame"]).any())

    def test_conserva_que_equipo_era_A(self):
        for a in (0., 1.):                                   # al volver a analizar, los nombres del entrenador siguen en su equipo
            d = self.d.assign(team_vote=self.d["track_id"].map(lambda t: a if t < 11 or t > 29 else 1 - a))
            r = equipos.corrige("", d, dict(fps=FPS), self.m)
            self.assertEqual(r.loc[(d["track_id"] == 3).to_numpy(), "team_vote"].iloc[0], a)

    def test_un_solo_equipo_no_se_inventa_otro(self):
        d, m = partido({t: (lambda i: "A") for t in range(1, 12)})
        meta = dict(fps=FPS)
        self.assertIs(equipos.corrige("", d, meta, m), d)
        self.assertIn("motivo", meta["team_split"])

    def test_partido_largo_con_un_seguimiento_enorme(self):
        antes, equipos.MAX_AJUSTE = equipos.MAX_AJUSTE, 400
        try:
            q = {t: (lambda i, t=t: "A" if t % 2 else "B") for t in range(1, 7)}
            d, m = partido(q, 450)                           # cada uno pasa del tope por sí solo
            r = equipos.corrige("", d, dict(fps=FPS), m)
        finally:
            equipos.MAX_AJUSTE = antes
        v = r.groupby(d["track_id"].to_numpy())["team_vote"].agg(lambda x: tuple(x.unique()))
        self.assertEqual((len(set(v[[1, 3, 5]])), len(set(v[[2, 4, 6]]))), (1, 1))
        self.assertNotEqual(v[1], v[2])

    def test_colores_por_tramo(self):
        meta = dict(fps=FPS, track_lab={"30": [0, 0, 0], "1": [0, 0, 0]})
        r = equipos.corrige("", self.d, meta, self.m)
        nuevo = str(int(r.loc[(self.d["track_id"] == 30).to_numpy(), "track_id"].max()))
        self.assertGreater(meta["track_lab"][nuevo][1], meta["track_lab"]["30"][1] + 15)   # la segunda mitad es roja

    def test_avisa_si_las_equipaciones_se_confunden(self):
        self.assertFalse(self.meta["team_split"]["parecidas"])
        self.assertLess(self.meta["team_split"]["saltos"], .02)

    def test_los_dorsales_siguen_a_su_jugador(self):
        num = {f"30:{a}-{b}": dict(num=n, tid=30, f0=a, f1=b, team="A") for a, b, n in ((0, 100, 7), (200, 290, 9), (100, 200, 4))}
        num["30:9000-9100"] = dict(num=1, tid=30, f0=9000, f1=9100)
        q = equipos.lleva_dorsales(num, self.d, self.r)
        por = {v["num"]: v for v in q.values()}
        self.assertEqual(set(por), {7, 9})                   # la lectura a caballo del cambio no se sabe de quién es
        self.assertEqual(por[7]["tid"], 30)
        self.assertNotEqual(por[9]["tid"], 30)
        self.assertNotEqual(por[7]["team"], por[9]["team"])
        self.assertIn(f"{por[9]['tid']}:200-290", q)

    def test_pocos_recortes_no_toca_nada(self):
        d, m = partido({1: lambda i: "A", 2: lambda i: "B"}, 20)
        self.assertIs(equipos.corrige("", d, dict(fps=FPS), m), d)


if __name__ == "__main__":
    unittest.main()
