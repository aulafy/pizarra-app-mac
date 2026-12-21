#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ventanas_trayectorias.py
Módulo para cargar datos de seguimiento multi‑agente de fútbol y generar
ventanas de entrenamiento para modelos de trayectoria (imputación y predicción).

Requisitos:
    * numpy
    * torch
    * python estándar (gzip, json, pathlib, hashlib, random, argparse)

Sólo se usan numpy y torch como dependencias externas.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import pathlib
import random
import hashlib
from typing import Callable, Dict, Iterable, List, Tuple, Union

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

# --------------------------------------------------------------------------- #
# UTILIDADES DE CARGA Y CACHE
# --------------------------------------------------------------------------- #

ESTADO_VOCAB: Dict[str, int] = {
    "juego": 0,
    "parada": 1,
    "fuera": 2,
    "tiempo_extra": 3,
    "descanso": 4,
    # se añaden más códigos conforme aparezcan en los archivos
}


def _hash_path(path: pathlib.Path) -> str:
    """Hash (MD5) del nombre absoluto del archivo – sirve para el nombre del
    fichero de cache."""
    return hashlib.md5(str(path.resolve()).encode()).hexdigest()


def cargar_partido(path: Union[str, pathlib.Path]) -> dict:
    """
    Carga un partido a partir del archivo *.json.gz.

    Parámetros
    ----------
    path : str o pathlib.Path
        Ruta al archivo comprimido.

    Devuelve
    --------
    dict
        Diccionario con los siguientes arrays (todos numpy, dtype especificado):
        - ``pos``        : (T, N, 2)  float32   posición X/Y en metros.
        - ``vis``        : (T, N)    bool      visibilidad del agente.
        - ``equipo``     : (N,)      int8      0 o 1.
        - ``portero``    : (N,)      bool      si es portero.
        - ``balon``      : (T, 3)    float32   (x, y, z) en metros.
        - ``balon_vis``  : (T,)      bool      visibilidad del balón.
        - ``poseedor``   : (T,)      int16     índice de agente (‑1 si ninguno).
        - ``estado``     : (T,)      int8      código entero según vocabulario.
        - ``t``          : (T,)      float32   tiempo en segundos.
        - ``largo``      : float32   largo del campo (m).
        - ``ancho``      : float32   ancho del campo (m).
        - ``perfil``     : str       descripción del campo.
    """
    path = pathlib.Path(path)
    cache_path = path.with_suffix('.npz')
    # comprobamos cache válida (misma mtime)
    if cache_path.is_file():
        cache_mtime = cache_path.stat().st_mtime
        if abs(cache_mtime - path.stat().st_mtime) < 1e-3:
            data = np.load(cache_path, allow_pickle=False)
            # reconstruir dict
            result = {k: data[k] for k in data.files}
            # campo "perfil" lo guardamos como bytes; lo decodificamos
            result["perfil"] = result["perfil"].astype(str)
            return result

    # ---------- PARSEO ----------
    with gzip.open(path, "rt", encoding="utf-8") as f:
        raw = json.load(f)

    hz = raw["hz"]
    campo = raw["campo"]
    largo = float(campo["largo"])
    ancho = float(campo["ancho"])
    perfil = str(campo["perfil"])

    frames = raw["frames"]
    T = len(frames)

    # se asume que el número y orden de agentes es constante en todo el archivo
    agentes0 = frames[0]["agentes"]
    N = len(agentes0)

    # pre‑allocación
    pos = np.empty((T, N, 2), dtype=np.float32)
    vis = np.empty((T, N), dtype=np.bool_)
    equipo = np.empty((N,), dtype=np.int8)
    portero = np.empty((N,), dtype=np.bool_)
    balon = np.empty((T, 3), dtype=np.float32)
    balon_vis = np.empty((T,), dtype=np.bool_)
    poseedor = np.empty((T,), dtype=np.int16)
    estado = np.empty((T,), dtype=np.int8)
    tiempo = np.empty((T,), dtype=np.float32)

    # rellenamos metadatos de agentes (constantes)
    for i, ag in enumerate(agentes0):
        equipo[i] = int(ag["equipo"])
        portero[i] = bool(ag["portero"])

    # mapeo de estados
    estado_vocab_local = ESTADO_VOCAB.copy()
    next_code = max(estado_vocab_local.values()) + 1

    for ti, frm in enumerate(frames):
        tiempo[ti] = float(frm["t"])
        # estado
        st = frm["estado"]
        if st not in estado_vocab_local:
            estado_vocab_local[st] = next_code
            next_code += 1
        estado[ti] = estado_vocab_local[st]

        # balón
        bal = frm["balon"]
        balon[ti, 0] = float(bal["x"])
        balon[ti, 1] = float(bal["y"])
        balon[ti, 2] = float(bal["z"])
        balon_vis[ti] = bool(bal["visible"])

        # poseedor
        if frm["poseedor"] is None:
            poseedor[ti] = -1
        else:
            # el poseedor es una cadena "team-idx", buscamos el índice del agente
            pid = int(frm["poseedor"].split("-")[1])
            poseedor[ti] = pid

        # agentes
        for i, ag in enumerate(frm["agentes"]):
            pos[ti, i, 0] = float(ag["x"])
            pos[ti, i, 1] = float(ag["y"])
            vis[ti, i] = bool(ag["visible"])

    # Guardamos cache (sin pickle)
    np.savez_compressed(
        cache_path,
        pos=pos,
        vis=vis,
        equipo=equipo,
        portero=portero,
        balon=balon,
        balon_vis=balon_vis,
        poseedor=poseedor,
        estado=estado,
        t=tiempo,
        largo=np.float32(largo),
        ancho=np.float32(ancho),
        perfil=np.array([perfil.encode("utf-8")], dtype=np.bytes_),
        allow_pickle=False,
    )
    # Actualizamos mtime del cache para que coincida con el original
    os.utime(cache_path, (path.stat().st_atime, path.stat().st_mtime))

    return {
        "pos": pos,
        "vis": vis,
        "equipo": equipo,
        "portero": portero,
        "balon": balon,
        "balon_vis": balon_vis,
        "poseedor": poseedor,
        "estado": estado,
        "t": tiempo,
        "largo": np.float32(largo),
        "ancho": np.float32(ancho),
        "perfil": perfil,
    }


# --------------------------------------------------------------------------- #
# SEPARACIÓN DE SEGMENTOS CONTINUOS
# --------------------------------------------------------------------------- #

def _segmentos_continuos(
    estado: np.ndarray,
    tiempos: np.ndarray,
    hz: float,
    max_gap_s: float = 1.5,
) -> List[Tuple[int, int]]:
    """
    Devuelve una lista de pares ``(inicio, fin)`` (ambos inclusive‑inicio,
    exclusivo‑fin) que indican tramos donde:

    * ``estado == juego`` (código 0)
    * la diferencia temporal entre frames consecutivos es <= max_gap_s
    """
    max_gap = max_gap_s
    segmentos: List[Tuple[int, int]] = []
    start = None
    for i in range(len(estado)):
        ok = (estado[i] == ESTADO_VOCAB["juego"])
        if not ok:
            if start is not None:
                segmentos.append((start, i))
                start = None
            continue
        if start is None:
            start = i
            continue
        # comprobamos hueco temporal
        if tiempos[i] - tiempos[i - 1] > max_gap:
            segmentos.append((start, i))
            start = i
    if start is not None:
        segmentos.append((start, len(estado)))
    return segmentos


# --------------------------------------------------------------------------- #
# DATASET
# --------------------------------------------------------------------------- #

CameraMask = Union[None, str, Callable[[int, np.ndarray, np.ndarray], np.ndarray]]


class VentanasTrayectorias(Dataset):
    """
    Dataset de ventanas de observación / predicción.

    Cada elemento es un diccionario con los tensores:
        * ``x``          : (A, T, F_in)   características.
        * ``valido``     : (A,)           bool, agente real (incluye balón).
        * ``obs``        : (A, T)         bool, máscara de observación.
        * ``objetivo``   : (A, T, 2)      posición en metros.
        * ``metadata``   : dict con ``perfil``, ``file_idx`` y ``frame_start``.
    Donde:
        * ``A = max_agentes + 1`` (el último es el balón).
        * ``T = pasado + futuro``.
    """
    def __init__(
        self,
        files: List[Union[str, pathlib.Path]],
        pasado: int = 30,
        futuro: int = 10,
        paso: int = 5,
        max_agentes: int = 22,
        normalizar: bool = True,
        aumentar: bool = True,
        mascara_camara: CameraMask = None,
        seed: int = 0,
    ) -> None:
        """
        Parámetros
        ----------
        files : list
            Lista de rutas a los archivos *.json.gz.
        pasado, futuro, paso : int
            Número de frames de observación, de predicción y paso del deslizamiento.
        max_agentes : int
            Máximo número de agentes a representar (sin balón).
        normalizar : bool
            Si ``True`` se normalizan X/Y respecto al medio del campo y la
            velocidad se escala por 1/8.
        aumentar : bool
            Aplicar aumentos aleatorios (flip, intercambio de equipos).
        mascara_camara : None, 'franja' o callable
            Si es ``'franja'`` se genera una máscara sintética de cámara.
            Si es callable debe devolver una máscara bool (pasado, N).
        seed : int
            Semilla para los aumentos (para reproducibilidad).
        """
        super().__init__()
        self.files = [pathlib.Path(p) for p in files]
        self.pasado = pasado
        self.futuro = futuro
        self.paso = paso
        self.max_agentes = max_agentes
        self.normalizar = normalizar
        self.aumentar = aumentar
        self.mascara_camara = mascara_camara
        self.rng = np.random.default_rng(seed)

        # ---------- CARGA ----------
        self.partidos: List[dict] = [cargar_partido(p) for p in self.files]

        # velocidad (m/s) por agente y balón
        for d in self.partidos:
            pos = d["pos"]
            bal = d["balon"]
            hz = 1.0 / np.mean(np.diff(d["t"]))  # frecuencia aproximada
            vel = np.diff(pos, axis=0, prepend=pos[0:1]) * hz
            bal_vel = np.diff(bal, axis=0, prepend=bal[0:1]) * hz
            d["vel"] = vel.astype(np.float32)
            d["bal_vel"] = bal_vel.astype(np.float32)

        # ---------- VENTANAS ----------
        self._indices: List[Tuple[int, int]] = []   # (file_idx, frame_start)
        for f_idx, d in enumerate(self.partidos):
            hz = 1.0 / np.mean(np.diff(d["t"]))
            segs = _segmentos_continuos(d["estado"], d["t"], hz)
            for s0, s1 in segs:
                length = s1 - s0
                for start in range(s0, s1 - (self.pasado + self.futuro) + 1, self.paso):
                    self._indices.append((f_idx, start))

    def __len__(self) -> int:
        return len(self._indices)

    # --------------------------------------------------------------------- #
    # Funciones auxiliares de augmentación y cámara
    # --------------------------------------------------------------------- #

    def _generar_mascara_camara(
        self,
        balon_pos: np.ndarray,          # (pasado, 2)
        agente_pos: np.ndarray,         # (pasado, N, 2)
    ) -> np.ndarray:
        """
        Genera una máscara (pasado, N) indicando si cada agente está dentro de
        la ventana simulada. Sólo implementa el modo 'franja'.
        """
        pasado = balon_pos.shape[0]
        N = agente_pos.shape[1]

        # Parámetros aleatorios por ventana
        ancho_ventana = self.rng.uniform(35.0, 60.0)          # metros
        jitter = self.rng.uniform(-5.0, 5.0, size=pasado)    # desplazamiento x

        # centro de la ventana sigue al balón en x más jitter
        centro = balon_pos[:, 0] + jitter

        # máscara
        mask = np.zeros((pasado, N), dtype=np.bool_)
        for t in range(pasado):
            left = centro[t] - ancho_ventana / 2.0
            right = centro[t] + ancho_ventana / 2.0
            mask[t] = (agente_pos[t, :, 0] >= left) & (agente_pos[t, :, 0] <= right)
        return mask

    # --------------------------------------------------------------------- #
    # __getitem__
    # --------------------------------------------------------------------- #

    def __getitem__(self, idx: int) -> dict:
        f_idx, start = self._indices[idx]
        d = self.partidos[f_idx]

        T = self.pasado + self.futuro
        N = d["pos"].shape[1]
        A = self.max_agentes + 1  # + balón

        # ------- SLICES -------
        pos_slice = d["pos"][start:start + T]            # (T, N, 2)
        vis_slice = d["vis"][start:start + T]            # (T, N)
        vel_slice = d["vel"][start:start + T]            # (T, N, 2)

        balon_slice = d["balon"][start:start + T]        # (T, 3)
        balon_vis_slice = d["balon_vis"][start:start + T]  # (T,)
        balon_vel_slice = d["bal_vel"][start:start + T, :2]  # (T, 2)

        # ------- FEATURE BUILDING -------
        # Normalización opcional
        if self.normalizar:
            pos_norm = pos_slice.copy()
            pos_norm[..., 0] /= (d["largo"] / 2.0)
            pos_norm[..., 1] /= (d["ancho"] / 2.0)

            balon_norm = balon_slice[:, :2].copy()
            balon_norm[..., 0] /= (d["largo"] / 2.0)
            balon_norm[..., 1] /= (d["ancho"] / 2.0)

            vel_norm = vel_slice / 8.0
            balon_vel_norm = balon_vel_slice / 8.0
        else:
            pos_norm = pos_slice
            balon_norm = balon_slice[:, :2]
            vel_norm = vel_slice
            balon_vel_norm = balon_vel_slice

        # One‑hot de equipo
        eq_onehot = np.zeros((N, 2), dtype=np.float32)
        eq_onehot[np.arange(N), d["equipo"]] = 1.0

        # Portero
        portero_float = d["portero"].astype(np.float32)

        # ---------- AGENTE FEATURES ----------
        # shape (N, T, F_in)
        F_in = 8
        agents_feat = np.zeros((N, T, F_in), dtype=np.float32)

        # x, y
        agents_feat[:, :, 0] = pos_norm[..., 0].T
        agents_feat[:, :, 1] = pos_norm[..., 1].T
        # vx, vy
        agents_feat[:, :, 2] = vel_norm[..., 0].T
        agents_feat[:, :, 3] = vel_norm[..., 1].T
        # equipo one‑hot
        agents_feat[:, :, 4] = eq_onehot[:, 0][:, None]
        agents_feat[:, :, 5] = eq_onehot[:, 1][:, None]
        # portero
        agents_feat[:, :, 6] = portero_float[:, None]
        # es balón (0)
        # deja el último canal en 0

        # ---------- BALL FEATURES ----------
        ball_feat = np.zeros((1, T, F_in), dtype=np.float32)
        ball_feat[0, :, 0] = balon_norm[:, 0]
        ball_feat[0, :, 1] = balon_norm[:, 1]
        ball_feat[0, :, 2] = balon_vel_norm[:, 0]
        ball_feat[0, :, 3] = balon_vel_norm[:, 1]
        # equipo_onehot = 0,0
        # portero = 0
        ball_feat[0, :, 7] = 1.0  # es balón

        # ---------- CONCATENAR ----------
        all_feat = np.concatenate([agents_feat, ball_feat], axis=0)   # (N+1, T, F_in)

        # ---------- PAD ----------
        padded_feat = np.zeros((A, T, F_in), dtype=np.float32)
        valid_mask = np.zeros((A,), dtype=np.bool_)
        n_real = min(N, self.max_agentes)
        padded_feat[:n_real] = all_feat[:n_real]
        padded_feat[n_real] = ball_feat[0]  # balón siempre al final
        valid_mask[:n_real] = True
        valid_mask[n_real] = True  # balón

        # ---------- OBJETIVO (posiciones en metros) ----------
        objetivo = np.zeros((A, T, 2), dtype=np.float32)
        objetivo[:n_real, :, :] = pos_slice[:, :n_real].transpose(1, 0, 2)   # (T, N, 2) → (N, T, 2)
        objetivo[n_real, :, :] = balon_slice[:, :2]

        # ---------- OBSERVACIÓN ----------
        obs = np.zeros((A, T), dtype=np.bool_)
        # pasado
        obs[:n_real, :self.pasado] = vis_slice[:self.pasado, :n_real].T
        obs[n_real, :self.pasado] = balon_vis_slice[:self.pasado]

        # máscara de cámara opcional
        if self.mascara_camara is not None:
            if isinstance(self.mascara_camara, str) and self.mascara_camara == "franja":
                cam_mask = self._generar_mascara_camara(
                    balon_norm[:self.pasado], pos_norm[:self.pasado]
                )
                obs[:n_real, :self.pasado] &= cam_mask
                # el balón siempre visible cuando está dentro del campo; la
                # máscara sintética lo mantiene visible.
            elif callable(self.mascara_camara):
                cam_mask = self.mascara_camara(self.pasado, pos_norm[:self.pasado], balon_norm[:self.pasado])
                obs[:n_real, :self.pasado] &= cam_mask
            else:
                raise ValueError("Tipo de máscara de cámara no soportado")

        # ---------- AUMENTOS ----------
        if self.aumentar:
            # flip izquierda‑derecha (y -> -y)
            if self.rng.random() < 0.5:
                padded_feat[:, :, 1] = -padded_feat[:, :, 1]
                # objetivo también
                objetivo[:, :, 1] = -objetivo[:, :, 1]

            # flip dirección de ataque (x -> -x)
            if self.rng.random() < 0.5:
                padded_feat[:, :, 0] = -padded_feat[:, :, 0]
                objetivo[:, :, 0] = -objetivo[:, :, 0]

            # intercambio de equipos (swap columnas one‑hot)
            if self.rng.random() < 0.5:
                # columnas 4 y 5 son los one‑hot de equipo
                padded_feat[:, :, [4, 5]] = padded_feat[:, :, [5, 4]]

        # ---------- CONVERSIÓN A TENSORES ----------
        x = torch.from_numpy(padded_feat)            # (A, T, F_in)
        valido = torch.from_numpy(valid_mask)       # (A,)
        obs_t = torch.from_numpy(obs)               # (A, T)
        objetivo_t = torch.from_numpy(objetivo)     # (A, T, 2)

        metadata = {
            "perfil": d["perfil"],
            "file_idx": f_idx,
            "frame_start": start,
        }

        return {
            "x": x,
            "valido": valido,
            "obs": obs_t,
            "objetivo": objetivo_t,
            "metadata": metadata,
        }


# --------------------------------------------------------------------------- #
# UTILIDADES DE DIVISIÓN Y ESTADÍSTICAS
# --------------------------------------------------------------------------- #

def dividir_por_partido(
    files: Iterable[Union[str, pathlib.Path]],
    val: float = 0.1,
    test: float = 0.1,
    semilla: int = 0,
) -> Tuple[List[pathlib.Path], List[pathlib.Path], List[pathlib.Path]]:
    """
    Divide la lista de archivos en entrenamiento, validación y test
    (nunca divide dentro de un mismo partido).

    Parámetros
    ----------
    files : iterable
        Rutas a los archivos.
    val, test : float
        Fracción del total para validación y test.
    semilla : int
        Semilla del generador aleatorio.

    Devuelve
    -------
    tuple(list, list, list)
        Listas de rutas para train, val y test.
    """
    rnd = random.Random(semilla)
    files = list(files)
    rnd.shuffle(files)

    n = len(files)
    n_test = int(round(n * test))
    n_val = int(round(n * val))
    test_files = files[:n_test]
    val_files = files[n_test:n_test + n_val]
    train_files = files[n_test + n_val:]

    return train_files, val_files, test_files


def estadisticas(dataset: Dataset) -> dict:
    """
    Calcula estadísticas básicas del dataset.

    Parámetros
    ----------
    dataset : torch.utils.data.Dataset
        Instancia del dataset.

    Devuelve
    -------
    dict con:
        * ``num_windows`` : número total de ventanas.
        * ``mean_obs_frac`` : fracción media de observaciones (past).
        * ``speed_percentiles`` : percentiles 0‑100 de la velocidad (m/s) en
          los frames observados.
    """
    total_obs = 0
    total_cells = 0
    velocidades = []

    for i in range(len(dataset)):
        item = dataset[i]
        # obs mask incluye pasado y futuro; sólo nos interesan pasado
        obs = item["obs"]
        past_obs = obs[:, :dataset.pasado].numpy()
        total_obs += past_obs.sum()
        total_cells += past_obs.size

        # velocidad = sqrt(vx^2 + vy^2) a partir de ``x`` (col 2 y 3)
        vel = item["x"][:, :, 2:4].numpy()  # (A, T, 2)
        speed = np.linalg.norm(vel, axis=2)  # (A, T)
        velocidades.append(8.0 * speed[:, :dataset.pasado][past_obs])   # vuelve a m/s (las características van /8)

    mean_obs_frac = total_obs / total_cells if total_cells > 0 else 0.0
    all_speeds = np.concatenate([s.ravel() for s in velocidades]) if velocidades else np.array([])
    perc = np.percentile(all_speeds, [0, 25, 50, 75, 100]) if all_speeds.size else np.zeros(5)

    return {
        "num_windows": len(dataset),
        "mean_obs_frac": float(mean_obs_frac),
        "speed_percentiles": perc.tolist(),
    }


# --------------------------------------------------------------------------- #
# MAIN
# --------------------------------------------------------------------------- #

def _recopilar_archivos(carpeta: pathlib.Path) -> List[pathlib.Path]:
    return sorted(carpeta.rglob("*.json.gz"))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Construye datasets de ventanas a partir de archivos de tracking."
    )
    parser.add_argument("carpeta", type=str, help="Carpeta que contiene los *.json.gz")
    parser.add_argument("--pasado", type=int, default=30, help="Frames de observación")
    parser.add_argument("--futuro", type=int, default=10, help="Frames de predicción")
    parser.add_argument("--paso", type=int, default=5, help="Deslizamiento de ventana")
    parser.add_argument("--max_agentes", type=int, default=22, help="Número máximo de agentes")
    parser.add_argument("--seed", type=int, default=0, help="Semilla aleatoria")
    parser.add_argument("--camara", type=str, default=None,
                        help="Tipo de máscara de cámara ('franja' o None)")
    args = parser.parse_args()

    carpeta = pathlib.Path(args.carpeta)
    archivos = _recopilar_archivos(carpeta)
    if not archivos:
        print("No se encontraron archivos *.json.gz en la carpeta.")
        return

    train_f, val_f, test_f = dividir_por_partido(archivos, val=0.1, test=0.1, semilla=args.seed)

    print(f"Archivos: {len(archivos)}  ->  train:{len(train_f)}  val:{len(val_f)}  test:{len(test_f)}")

    train_ds = VentanasTrayectorias(
        train_f,
        pasado=args.pasado,
        futuro=args.futuro,
        paso=args.paso,
        max_agentes=args.max_agentes,
        normalizar=True,
        aumentar=True,
        mascara_camara=args.camara,
        seed=args.seed,
    )
    val_ds = VentanasTrayectorias(
        val_f,
        pasado=args.pasado,
        futuro=args.futuro,
        paso=args.paso,
        max_agentes=args.max_agentes,
        normalizar=True,
        aumentar=False,
        mascara_camara=args.camara,
        seed=args.seed + 1,
    )
    test_ds = VentanasTrayectorias(
        test_f,
        pasado=args.pasado,
        futuro=args.futuro,
        paso=args.paso,
        max_agentes=args.max_agentes,
        normalizar=True,
        aumentar=False,
        mascara_camara=args.camara,
        seed=args.seed + 2,
    )

    print("\n--- Estadísticas del conjunto de entrenamiento ---")
    print(estadisticas(train_ds))

    loader = DataLoader(train_ds, batch_size=16, shuffle=True, num_workers=0, collate_fn=lambda x: {
        "x": torch.stack([e["x"] for e in x]),
        "valido": torch.stack([e["valido"] for e in x]),
        "obs": torch.stack([e["obs"] for e in x]),
        "objetivo": torch.stack([e["objetivo"] for e in x]),
    })

    batch = next(iter(loader))
    print("\n--- Forma del primer batch ---")
    print("x        :", batch["x"].shape)        # (B, A, T, F_in)
    print("valido   :", batch["valido"].shape)   # (B, A)
    print("obs      :", batch["obs"].shape)      # (B, A, T)
    print("objetivo :", batch["objetivo"].shape) # (B, A, T, 2)


if __name__ == "__main__":
    main()
