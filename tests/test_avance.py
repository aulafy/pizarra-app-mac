"""Un análisis cortado sigue donde iba; con otro vídeo, otros ajustes o un guardado roto, empieza de cero."""
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analytics.avance import Avance, firma, video_preparado  # noqa: E402
from analytics.tiempos import Cronometro  # noqa: E402

with tempfile.TemporaryDirectory() as t:
    d, v, py = Path(t) / "avance", Path(t) / "v.mp4", Path(t) / "codigo.py"
    v.write_bytes(b"video"); py.write_text("a = 1")
    f = firma(v, "ajustes", [py])
    filas, cortes = [1, 2, 3], []
    a = Avance(d, f)
    assert a.leer() is None and a.toca()
    a.guardar(dict(siguiente=6), dict(rows=filas, cuts=cortes))
    assert not a.toca()                                    # recién guardado
    filas += [4, 5]; cortes.append(8)
    a.guardar(dict(siguiente=10), dict(rows=filas, cuts=cortes))
    # se corta después de escribir la parte y antes que el estado: vale lo anterior
    (d / "parte_0002.pkl").write_bytes(b"a medias")
    b = Avance(d, f); e, ls = b.leer()
    assert e == dict(siguiente=10) and ls == dict(rows=[1, 2, 3, 4, 5], cuts=[8]), (e, ls)
    ls["rows"].append(6)
    b.guardar(dict(siguiente=12), ls)                      # y sigue añadiendo encima de esa parte
    e, ls = Avance(d, f).leer()
    assert e["siguiente"] == 12 and ls["rows"] == [1, 2, 3, 4, 5, 6]
    assert video_preparado(d, v)

    (d / "estado.pkl").write_bytes(b"roto")
    assert Avance(d, f).leer() is None and not d.exists()  # se limpia: no se mezcla con lo nuevo

    for cambio in ("ajustes", "codigo", "video"):
        a = Avance(d, firma(v, "ajustes", [py])); a.guardar(dict(siguiente=1), dict(rows=[1]))
        if cambio == "codigo":
            py.write_text("a = 2")
        if cambio == "video":
            v.write_bytes(b"otro video"); assert not video_preparado(d, v)
        assert Avance(d, firma(v, "otros" if cambio == "ajustes" else "ajustes", [py])).leer() is None, cambio

    # abrir un modelo de Core ML cambia la fecha de su carpeta, no el modelo
    m = Path(t) / "m.mlpackage"; m.mkdir(); (m / "pesos").write_bytes(b"1"); antes = firma(v, "", [m])
    (m / "Manifest.json").write_text("{}"); os.utime(m, (1, 1))
    assert firma(v, "", [m]) == antes
    (m / "pesos").write_bytes(b"22"); assert firma(v, "", [m]) != antes

    # sin poder escribir, el análisis sigue
    (Path(t) / "archivo").write_text("")
    Avance(Path(t) / "archivo" / "x", f).guardar({}, dict(rows=[1]))

    # tiempo restante al reanudar al 50 %: con 100 s por cada 10 %, faltan unos 500 s, no unos segundos
    ahora = [0.0]
    c = Cronometro(Path(t) / "tiempos.json", 200.0, reloj=lambda: ahora[0]); c.reanudado = True
    c.paso("teams", 0); primero = c.paso("analysis", 0.5)
    ahora[0] = 100.0
    luego = c.paso("analysis", 0.6)
    assert 400 <= primero and 350 <= luego <= 900, (primero, luego)
    c.fin(); assert not (Path(t) / "tiempos.json").exists()   # un tiempo a medias no enseña nada
print("avance: ok")
