"""Exportar un partido e importarlo en otra Pizarra; y archivos dañados o hechos con mala idea."""
import io
import json
import sys
import tempfile
import zipfile
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analytics import biblioteca, paquete  # noqa: E402

MID = "p20261201_100000_ab12"
VIDEO = b"\x00\x00\x00\x18ftypmp42" + bytes(range(256)) * 9000
FICHA = dict(id=MID, title='Rayo "B" – Getafe', status="ready", demo=False, our="A", players={"A7": "Iñaki"}, error="no sale",
             teams={"A": {"name": "Rayo", "color": "#112233"}, "B": {"name": "Getafe", "color": "#ffffff"}})


@contextmanager
def casa(con_partido=False):
    """Una Pizarra vacía en una carpeta temporal."""
    antes = (biblioteca.ROOT, biblioteca.DATA, biblioteca.COPIAS, paquete.ROOT)
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        biblioteca.ROOT = paquete.ROOT = t; biblioteca.DATA = t / "web/data"; biblioteca.COPIAS = t / "copias"
        for d in ("web/data", "output", "uploads"):
            (t / d).mkdir(parents=True)
        try:
            if con_partido:
                with biblioteca.editar() as ms:
                    ms.append(dict(FICHA))
                biblioteca.guardar_cuaderno(dict(books={f"{MID}|A": {"plans": {"team": {"good": "ñ"}}}}, reviews={MID: {"0": 1}},
                                                 players=[dict(id="x", name="Iñaki", scope=f"match:{MID}:A"), dict(id="y", name="Otro", scope="match:otro:A")]))
                (t / f"uploads/{MID}.mp4").write_bytes(VIDEO)
                o = t / "output" / MID; o.mkdir()
                (o / "meta.json").write_text(json.dumps(dict(fps=30, video_path=f"~/{MID}.mp4", camera_flow="/x")))
                (o / "tracks.csv").write_text("a,b\n1,2\n"); (o / "resumen.mp4").write_bytes(b"x")
                (t / f"web/data/{MID}.json").write_text('{"meta": {}}'); (t / f"web/data/{MID}.jpg").write_bytes(b"\xff\xd8\xff0")
                (t / f"web/data/{MID}_guia.json").write_text("{}")
            yield t
        finally:
            biblioteca.ROOT, biblioteca.DATA, biblioteca.COPIAS, paquete.ROOT = antes


def hecho() -> bytes:
    with casa(True) as t, paquete.Paquete(biblioteca.leer()[0], "1.0") as p:
        b = io.BytesIO(); p.enviar(b)
        assert len(b.getvalue()) == p.tamano, (len(b.getvalue()), p.tamano)
        return b.getvalue()


BUENO = hecho()


def rehacer(fuera=None, datos=None, sin=()) -> bytes:
    """El archivo bueno con cambios: {nombre: bytes} por fuera o dentro de datos.zip."""
    def zipd(orig: bytes, cambios: dict, stored: bool) -> bytes:
        b = io.BytesIO()
        with zipfile.ZipFile(io.BytesIO(orig)) as a, zipfile.ZipFile(b, "w", zipfile.ZIP_STORED if stored else zipfile.ZIP_DEFLATED) as z:
            todo = {n: a.read(n) for n in a.namelist()}; todo.update(cambios)
            for n, v in todo.items():
                if n not in sin:
                    z.writestr(n, v)
        return b.getvalue()
    with zipfile.ZipFile(io.BytesIO(BUENO)) as a:
        dz = zipd(a.read("datos.zip"), datos or {}, False)
    return zipd(BUENO, {"datos.zip": dz, **(fuera or {})}, True)


def importar(t: Path, b: bytes) -> dict:
    f = t / "x.pizarra"; f.write_bytes(b)
    try:
        return paquete.importar(f)
    finally:
        f.unlink()


def rechaza(b: bytes, error=paquete.NoValido) -> str:
    with casa() as t:
        antes = sorted(p for p in t.rglob("*") if "lock" not in p.name)
        try:
            importar(t, b)
        except error as e:
            queda = sorted(p for p in t.rglob("*") if "lock" not in p.name)
            assert queda == antes, queda
            return str(e)
        raise AssertionError("lo ha aceptado")


def test_ida_y_vuelta():
    with casa() as t:
        m = importar(t, BUENO)
        assert m["status"] == "ready" and m["players"] == {"A7": "Iñaki"} and "error" not in m and m["title"] == "Rayo ”B” – Getafe"
        assert (t / f"uploads/{MID}.mp4").read_bytes() == VIDEO == (t / f"uploads/{MID}.orig.mp4").read_bytes() == (t / f"web/data/{MID}.mp4").read_bytes()
        meta = json.loads((t / f"output/{MID}/meta.json").read_text())
        assert meta["video_path"] == f"uploads/{MID}.mp4" and "/Users" not in json.dumps(meta)
        assert (t / f"output/{MID}/tracks.csv").read_text() == "a,b\n1,2\n" and not (t / f"output/{MID}/resumen.mp4").exists()
        assert (t / f"web/data/{MID}_guia.json").exists() and (t / f"web/data/{MID}.jpg").exists()
        c = biblioteca.leer(biblioteca.CUADERNO)
        assert c["books"][f"{MID}|A"]["plans"]["team"]["good"] == "ñ" and c["reviews"][MID] == {"0": 1} and [p["id"] for p in c["players"]] == ["x"]
        try:
            importar(t, BUENO); raise AssertionError("repetido")
        except FileExistsError:
            assert (t / f"uploads/{MID}.mp4").exists() and len(biblioteca.leer()) == 1


def test_no_sale_de_su_carpeta():
    with casa() as t:
        importar(t, rehacer(datos={"output/../../../malo.csv": b"x", "../malo.json": b"{}", "web/../../malo.html": b"x", "output/a.py": b"x", "output/a.html": b"x", "web/x.js": b"x"}))
        assert not [p for p in t.parent.glob("malo*")] and not [p for p in t.rglob("*") if p.name.startswith("malo") or p.suffix in (".py", ".html", ".js")]


def test_los_textos_no_llevan_codigo():
    with casa() as t:
        f = dict(FICHA, title="<img src=x onerror=alert(1)>", teams={"A": {"name": '"><script>', "color": "red;background:url(x)"}, "B": {"name": "b", "color": "#ffffff"}})
        importar(t, rehacer(datos={"ficha.json": json.dumps(f).encode(), "web/json": b'{"meta": {"fps": "<b>"}}', "output/tracks.csv": b"<b>,1"}))
        todo = (t / "web/data/matches.json").read_text() + (t / f"web/data/{MID}.json").read_text() + (t / f"output/{MID}/tracks.csv").read_text()
        assert "<" not in todo and biblioteca.leer()[0]["teams"]["A"]["color"] == "#3b82f6"


def test_archivos_malos():
    for b in (b"", b"hola", BUENO[:len(BUENO) // 2], rehacer(sin=("pizarra.json",)), rehacer(sin=("datos.zip",)), rehacer(sin=("video.mp4",)),
              rehacer(sin=("web/json",)), rehacer(sin=("output/meta.json",)), rehacer(sin=("ficha.json",)),
              rehacer({"pizarra.json": b"{"}), rehacer({"pizarra.json": b"[]"}), rehacer({"pizarra.json": b'{"pizarra": 1, "id": "../../x"}'}),
              rehacer({"video.mp4": b"#!/bin/sh"}), rehacer(datos={"ficha.json": b"[]"}), rehacer(datos={"ficha.json": b'{"teams": 1}'}), rehacer(datos={"output/meta.json": b"[]"})):
        assert rechaza(b)
    assert "versión más nueva" in rechaza(rehacer({"pizarra.json": json.dumps(dict(pizarra=2, id=MID)).encode()}))


def test_bomba():
    paquete.MAX_DATOS, antes = 1000, paquete.MAX_DATOS
    try:
        assert "espacio" in rechaza(rehacer(datos={"output/z.csv": b"0" * 5000}))
    finally:
        paquete.MAX_DATOS = antes


def test_un_byte_cambiado_se_nota():
    b = bytearray(BUENO); b[BUENO.index(VIDEO[:40]) + 5000] ^= 1
    assert rechaza(bytes(b))


def test_cuaderno_raro_no_impide_importar():
    with casa() as t:
        assert importar(t, rehacer(datos={"cuaderno.json": b'{"books": [], "players": [1], "reviews": 3}'}))["id"] == MID


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
    print("paquete: OK")
