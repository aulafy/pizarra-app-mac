"""Evaluación experimental de trajcal con tracking GRF externo proyectado a cámaras sintéticas.

Datos: https://github.com/Dtradke/grf_tracking_data (CSV original sin modificar).
Esto mide geometría con posiciones del simulador; no prueba detección en vídeo real.
Uso: .venv/bin/python -W ignore tests/eval_grf_trajcal.py RUTA.csv [--stride 5]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analytics import trajcal  # noqa: E402
from analytics.profile import DEFAULT  # noqa: E402
from sim_trajectories import IW, IH, grid_error, make_camera, project  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('csv', type=Path)
    ap.add_argument('--stride', type=int, default=5, help='Cada cuántos timesteps conservar uno')
    ap.add_argument('--seed', type=int, default=10)
    args = ap.parse_args()
    if args.stride < 1:
        ap.error('stride debe ser positivo')
    df = pd.read_csv(args.csv)
    needed = {'GAME_ID', 'TIMESTEP', 'PLAYER_ID', 'TEAM_ID', 'LOCATION_X', 'LOCATION_Y'}
    if not needed.issubset(df.columns):
        ap.error(f'Faltan columnas: {needed - set(df.columns)}')
    df = df[(df['TEAM_ID'].isin([0, 1])) & (df['TIMESTEP'] % args.stride == 0)].copy()
    # Conversión del esquema normalizado GRF indicada en el código de los autores.
    df['x'] = (df['LOCATION_X'] + 1) * DEFAULT.length / 2
    df['y'] = (df['LOCATION_Y'] + .42) * DEFAULT.width / .84
    rng = np.random.default_rng(args.seed)
    for game, data in df.groupby('GAME_ID', sort=True):
        _, H, camera = make_camera(DEFAULT, rng, 'stand')
        xy = data[['x', 'y']].to_numpy(float)
        uv, depth = project(H, xy)
        keep = (depth > 0) & (rng.random(len(xy)) >= .12)
        uv += rng.normal(0, 2.5, uv.shape)
        chosen = data.loc[keep]
        # No usamos los metadatos de equipo como prueba de saque de centro: los
        # timesteps del archivo no están documentados aquí como segundos reales.
        rows = [(int(f), int(i), float(u), float(v), 'player') for f, i, (u, v) in
                zip(chosen['TIMESTEP'], chosen['PLAYER_ID'], uv[keep])]
        estimate, diag = trajcal.solve(rows, IW, IH, DEFAULT)
        if estimate is None:
            print(f'partido {game}: sin solución ({diag.get("why")})', flush=True)
        else:
            median, p95 = grid_error(estimate, H, DEFAULT)
            print(f'partido {game}: {len(rows)} detecciones simuladas, altura {camera["C"][2]:.1f} m, '
                  f'error mediano {median:.2f} m, p95 {p95:.2f} m', flush=True)


if __name__ == '__main__':
    main()
