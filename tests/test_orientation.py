import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from analytics.metrics import canonical_orientation
from analytics.profile import DEFAULT
from analytics.trajcal import camera_H
H=np.linalg.inv(camera_H([52.5,-20,10,0,0.4,0,np.log(1400)],1920,1080)); H/=H[2,2]
R=np.array([[-1,0,105],[0,-1,68],[0,0,1.0]])
rows=[H]*20+[R@H]*3
df=pd.DataFrame([[i,0,*x.reshape(-1)] for i,x in enumerate(rows)],columns=['frame','segment',*[f'h{i}' for i in range(9)]])
out,n=canonical_orientation(df,{'width':1920,'height':1080},DEFAULT)
assert n==3, n
assert np.allclose(out[[f'h{i}' for i in range(9)]].to_numpy()[-1].reshape(3,3)/out[[f'h{i}' for i in range(9)]].to_numpy()[-1][8], H/H[2,2]), 'not restored'
print('ok orientación: 3 fotogramas girados corregidos')
