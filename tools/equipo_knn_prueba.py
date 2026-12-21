"""Prueba: clasificador de equipo por partido (histograma HSV del torso, k vecinos) entrenado con tramos seguros."""
import sys, json, cv2, numpy as np, pandas as pd
sys.path.insert(0, '.')
m = sys.argv[1]; o = f'output/{m}'
d = pd.read_csv(f'{o}/detections.csv'); vp = json.load(open(f'{o}/meta.json'))['video_path']
tv = d.dropna(subset=['team_vote']).groupby('track_id')['team_vote'].agg(lambda v: v.mode().iloc[0])
pur = d.dropna(subset=['team_vote']).groupby('track_id')['team_vote'].agg(lambda v: (v == v.mode().iloc[0]).mean())
n = d.groupby('track_id').size()
largos = [t for t in n.index if n[t] >= 250 and t in tv.index]
cap = cv2.VideoCapture(vp)

def feats(t, k=8):
    g = d[d.track_id == t]; g = g[(g.y2 - g.y1) >= (g.y2 - g.y1).quantile(0.5)]
    g = g.iloc[np.linspace(0, len(g) - 1, min(k, len(g))).astype(int)]
    F = []
    for _, b in g.iterrows():
        cap.set(1, int(b.frame)); ok, im = cap.read()
        if not ok: continue
        h, w = b.y2 - b.y1, b.x2 - b.x1
        c = im[int(b.y1 + .15 * h):int(b.y1 + .55 * h), int(b.x1 + .2 * w):int(b.x1 + .8 * w)]
        if c.size < 30: continue
        hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)
        grass = (hsv[..., 0] > 30) & (hsv[..., 0] < 90) & (hsv[..., 1] > 50)
        m_ = (~grass).astype(np.uint8)
        hh = cv2.calcHist([hsv], [0, 1, 2], m_, [8, 4, 4], [0, 180, 0, 256, 0, 256]).ravel()
        if hh.sum() < 10: continue
        F.append(np.sqrt(hh / hh.sum()))                     # Hellinger
    return np.array(F)

FE = {t: feats(t) for t in largos}
FE = {t: f for t, f in FE.items() if len(f) >= 4}
seguros = [t for t in FE if pur[t] >= 0.9]
Xtr = np.vstack([FE[t] for t in seguros]); ytr = np.concatenate([[tv[t]] * len(FE[t]) for t in seguros])
own = np.concatenate([[t] * len(FE[t]) for t in seguros])
cambios = {}
for t, F in FE.items():
    D = np.linalg.norm(F[:, None] - Xtr[None], axis=2); D[:, own == t] = 9   # sin mirarse a sí mismo
    nn = np.argsort(D, 1)[:, :7]
    votos = ytr[nn].mean(1)                                   # fracción de vecinos del equipo 1
    lejos = np.median(np.sort(D, 1)[:, :7]) > 0.55            # nada parecido: portero, árbitro, público
    p1 = (votos > 0.5).mean()
    new = 1.0 if p1 >= 0.85 else 0.0 if p1 <= 0.15 else None
    if new is not None and new != tv[t] and not lejos:
        cambios[int(t)] = new
print(m[-4:], 'largos', len(FE), 'seguros', len(seguros), 'cambios', len(cambios), sorted(cambios))
json.dump({str(k): v for k, v in cambios.items()}, open(sys.argv[2], 'w'))
ims = []
for t in list(cambios)[:24]:
    g = d[d.track_id == t]; g = g[(g.y2 - g.y1) >= (g.y2 - g.y1).quantile(0.5)]; b = g.iloc[len(g) // 2]
    cap.set(1, int(b.frame)); ok, im = cap.read()
    c = cv2.resize(im[int(b.y1):int(b.y2), int(b.x1):int(b.x2)], (80, 160))
    cv2.putText(c, f'{t}>{int(cambios[t])}', (2, 14), 0, .42, (0, 255, 255), 1); ims.append(c)
if ims:
    while len(ims) % 12: ims.append(np.zeros_like(ims[0]))
    cv2.imwrite(sys.argv[3], np.vstack([np.hstack(ims[i:i + 12]) for i in range(0, len(ims), 12)]))
