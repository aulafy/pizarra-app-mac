"""Mosaico con la calibración guardada (puntos rojos = líneas proyectadas) sobre 3 fotogramas de cada partido.
Uso: PYTHONPATH=. .venv/bin/python tools/ver_calibracion.py <clip> [...]  → output/calib_mosaico.jpg"""
import sys, json, cv2, numpy as np
from pathlib import Path
sys.path.insert(0, '.')
from analytics.calib_check import _samples, score_frame
from analytics.profile import from_meta
clips = sys.argv[1:]; filas = []
for c in clips:
    out = Path('output')/c; meta = json.loads((out/'meta.json').read_text()); pitch = from_meta(meta)
    z = np.load(out/'homs_final.npz'); fr = z['frames']; P = _samples(pitch)
    v = cv2.VideoCapture(f'uploads/{c}.mp4'); fila = []
    for q in (0.2, 0.5, 0.8):
        i = int(len(fr)*q); f, H = int(fr[i]), z['H'][i]
        v.set(1, f); ok, img = v.read()
        s = score_frame(img, H, pitch)
        pts = cv2.perspectiveTransform(P.reshape(-1,1,2).astype(np.float64), np.linalg.inv(H)).reshape(-1,2)
        for x, y in pts:
            if 0 <= x < img.shape[1] and 0 <= y < img.shape[0]: cv2.circle(img, (int(x), int(y)), 2, (0,0,255), -1)
        img = cv2.resize(img, (480, 270)); cv2.putText(img, f'{c[-4:]} f{f} s={s if s is None else round(s,2)}', (5,22), 0, 0.6, (0,255,255), 2)
        fila.append(img)
    filas.append(np.hstack(fila)); print(c, meta.get('calibration_check', {}).get('label'), meta.get('calibration_check', {}).get('score'))
cv2.imwrite('output/calib_mosaico.jpg', np.vstack(filas))
