"""Compara resultados por fotograma sin combinar detectores ni modificar métricas del partido."""
import argparse
import json
import math
from pathlib import Path


def chosen(record, threshold):
    options = [c for c in record['candidates'] if c[2] >= threshold]
    return max(options, key=lambda c: c[2]) if options else None


def classify(record, threshold):
    candidate = chosen(record, threshold)
    if candidate is None:
        return 'sin detección'
    return ('correcto' if math.dist(candidate[:2], record['gt']) <= 15 else 'incorrecto')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('first', type=Path)
    ap.add_argument('second', type=Path)
    ap.add_argument('--threshold', type=float, default=.10)
    args = ap.parse_args()
    if not 0 <= args.threshold <= 1:
        ap.error('threshold debe estar entre 0 y 1')
    data = [json.loads(p.read_text()) for p in (args.first, args.second)]
    if data[0]['clip'] != data[1]['clip']:
        ap.error('los archivos son de clips diferentes')
    rows = [{r['frame']: r for r in d['records']} for d in data]
    if len(rows[0]) != len(data[0]['records']) or len(rows[1]) != len(data[1]['records']):
        ap.error('hay fotogramas duplicados')
    if rows[0].keys() != rows[1].keys():
        ap.error('los archivos no contienen la misma muestra de fotogramas')
    counts = {}
    for frame in sorted(rows[0]):
        a, b = rows[0][frame], rows[1][frame]
        if a['gt'] != b['gt']:
            ap.error(f'anotaciones distintas en el fotograma {frame}')
        if a['gt'] is None:
            continue
        pair = classify(a, args.threshold), classify(b, args.threshold)
        counts[pair] = counts.get(pair, 0) + 1
        if pair[0] != pair[1]:
            print(f'{frame}: {pair[0]} / {pair[1]}')
    print('filas: primer detector; columnas: segundo detector')
    for a in ('correcto', 'incorrecto', 'sin detección'):
        print(a + ': ' + ', '.join(f'{b}={counts.get((a, b), 0)}' for b in ('correcto', 'incorrecto', 'sin detección')))
    print(f'fotogramas anotados: {sum(counts.values())}')


if __name__ == '__main__':
    main()
