"""Avance de la detección, guardado cada pocos minutos: si se va la luz o se cierra Pizarra, el análisis sigue donde iba.

Un partido entero son horas de detección. Aquí se guarda TODO lo que el bucle de pipeline.extract lleva entre fotogramas
(pistas con su Kalman, calibración suavizada, votos de equipo, movimiento de cámara…), así que seguir da lo mismo que no
haberse cortado. Las filas van en partes que solo se añaden; estado.pkl se cambia de golpe al final, de modo que un corte
mientras se guarda deja el avance anterior entero.
La firma (vídeo, ajustes, modelos y código) tiene que ser la misma: si algo cambió, se empieza de cero.
"""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import shutil
import time
from pathlib import Path

CADA_S = 300.0


def firma_video(video: Path) -> list:
    st = Path(video).stat()
    return [st.st_size, st.st_mtime_ns]


def firma(video: Path, ajustes: str, archivos: list[Path]) -> dict:
    """Código por contenido; modelos (pesados, y a veces carpetas) por tamaño y fecha."""
    h = hashlib.sha256(ajustes.encode())
    for f in archivos:
        f = Path(f)
        if f.suffix == ".py":
            h.update(f.read_bytes())
        else:                                              # al abrir un modelo, Core ML toca la carpeta y reescribe Manifest.json: no cuentan
            for x in sorted(y for y in f.rglob("*") if y.is_file() and y.name != "Manifest.json") if f.is_dir() else [f] * f.exists():
                h.update(repr((str(x.relative_to(f.parent)), x.stat().st_size, x.stat().st_mtime_ns)).encode())
    return dict(video=firma_video(video), resto=h.hexdigest())


def video_preparado(carpeta: Path, video: Path) -> bool:
    """El avance es de ESTE vídeo ya convertido: no hay que convertirlo otra vez (cambiaría y no valdría el avance)."""
    try:
        return json.loads((carpeta / "firma.json").read_text())["video"] == firma_video(video)
    except (OSError, ValueError, KeyError, TypeError):
        return False


def _escribir(f: Path, datos: bytes) -> None:
    tmp = f.with_suffix(".tmp")
    with tmp.open("wb") as h:
        h.write(datos); h.flush(); os.fsync(h.fileno())    # sin esto, un apagón puede dejar el archivo vacío
    tmp.replace(f)


class Avance:
    def __init__(self, carpeta: Path, firma: dict, cada: float = CADA_S, reloj=time.monotonic):
        self.d, self.firma, self.cada, self.reloj = Path(carpeta), firma, cada, reloj
        self.partes, self.hechas, self.ultima = 0, {}, None

    def leer(self) -> tuple[dict, dict] | None:
        """(estado, listas) del último guardado, o None si no hay, no vale o está roto (entonces se empieza limpio)."""
        try:
            if json.loads((self.d / "firma.json").read_text()) == self.firma:
                e = pickle.loads((self.d / "estado.pkl").read_bytes())
                listas: dict[str, list] = {k: [] for k in e["n"]}
                for i in range(e["partes"]):
                    for k, v in pickle.loads((self.d / f"parte_{i:04d}.pkl").read_bytes()).items():
                        listas[k].extend(v)
                if {k: len(v) for k, v in listas.items()} == e["n"]:
                    self.partes, self.hechas, self.ultima = e["partes"], dict(e["n"]), self.reloj()
                    return e["estado"], listas
        except Exception as x:  # noqa: BLE001             # pickle roto puede dar casi cualquier error
            if (self.d / "estado.pkl").exists():
                print(f"avance ilegible, se empieza de cero: {x}", flush=True)
        shutil.rmtree(self.d, ignore_errors=True)
        return None

    def toca(self) -> bool:
        return self.ultima is None or self.reloj() - self.ultima >= self.cada

    def guardar(self, estado: dict, listas: dict[str, list]) -> None:
        """Nunca para el análisis: sin sitio en el disco, sigue sin guardar."""
        self.ultima = self.reloj()
        try:
            self.d.mkdir(parents=True, exist_ok=True)
            if not (self.d / "firma.json").exists():
                _escribir(self.d / "firma.json", json.dumps(self.firma).encode())
            nuevas = {k: v[self.hechas.get(k, 0):] for k, v in listas.items()}
            _escribir(self.d / f"parte_{self.partes:04d}.pkl", pickle.dumps(nuevas, pickle.HIGHEST_PROTOCOL))
            n = {k: len(v) for k, v in listas.items()}
            _escribir(self.d / "estado.pkl", pickle.dumps(dict(partes=self.partes + 1, n=n, estado=estado), pickle.HIGHEST_PROTOCOL))
            self.partes += 1; self.hechas = n
        except Exception as x:  # noqa: BLE001
            print(f"no se pudo guardar el avance: {x}", flush=True)
