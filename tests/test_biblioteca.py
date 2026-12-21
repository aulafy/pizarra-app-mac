"""Guardado de la biblioteca: sin cambios perdidos entre procesos, recuperación de un archivo dañado y copia diaria."""
import json
import multiprocessing as mp
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analytics import biblioteca as B  # noqa: E402


def prepara(d: Path) -> None:
    B.ROOT, B.DATA, B.COPIAS = d, d / "web" / "data", d / "copias"
    B.DATA.mkdir(parents=True, exist_ok=True)


def suma(d: str, campo: str) -> None:
    prepara(Path(d))
    for _ in range(60):
        with B.editar() as ms:
            ms[0][campo] = ms[0].get(campo, 0) + 1


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as t:
        prepara(Path(t))
        assert B.leer() == []
        with B.editar() as ms:
            ms.append(dict(id="p1", title="á"))
            ms.append(dict(id="p2"))
        ps = [mp.Process(target=suma, args=(t, c)) for c in ("a", "a", "b", "b")]
        [p.start() for p in ps]; [p.join() for p in ps]
        m = B.leer()[0]
        assert (m["a"], m["b"], m["title"]) == (120, 120, "á"), m      # cuatro procesos a la vez, nada perdido

        try:                                                           # un error a mitad no guarda nada
            with B.editar() as ms:
                ms.clear(); raise KeyError
        except KeyError:
            pass
        assert len(B.leer()) == 2

        B.guardar_cuaderno(dict(books={"p1|A": {"plans": {"team": {"good": "x"}}}, "borrado|A": {}},
                                players=[dict(id="j1", name="Ana", scope="match:p1:A"), dict(id="j2", name="Leo", scope="team:Alevín")],
                                reviews={"p1": {"k1": 1}}))
        B.guardar_cuaderno(dict(books={"p1|B": {"group": "g"}}, reviews={"p1": {"k2": 2}}))
        c = B.leer(B.CUADERNO)
        assert set(c["books"]) == {"p1|A", "p1|B"} and c["reviews"] == {"p1": {"k1": 1, "k2": 2}} and len(c["players"]) == 2
        for malo in (dict(books={"p1": {}}), dict(books=[]), dict(reviews={"p1": {"k": 9}}), dict(players=[{}])):
            try:
                B.guardar_cuaderno(malo)
            except ValueError:
                continue
            raise AssertionError(malo)

        for k in range(1, 18):
            B.copiar(f"2026-01-{k:02d}")
        assert len(list(B.COPIAS.glob("*.zip"))) == B.CONSERVAR
        (B.COPIAS / "2026-02-01.zip").write_bytes(b"rota")             # una copia rota no impide usar la anterior
        (B.DATA / B.PARTIDOS).write_text('[{"id": "p1", ')
        assert [m["id"] for m in B.leer()] == ["p1", "p2"] and "17/01/2026" in B.AVISOS[0]
        assert len(list(B.DATA.glob("matches.ilegible-*.json"))) == 1  # lo dañado se aparta, no se borra
        assert json.loads((B.DATA / B.PARTIDOS).read_text())

        B.borrar_del_cuaderno("p1")
        c = B.leer(B.CUADERNO)
        assert not c["books"] and not c["reviews"] and [p["id"] for p in c["players"]] == ["j2"]
        assert not list(B.DATA.glob(".matches.json.*"))
    print("biblioteca: ok")
