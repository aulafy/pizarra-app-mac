"""Si la retransmisión encoge la imagen en una ventana (squeeze-back), recorta y amplía esos tramos en el propio
vídeo (copia del original en <video>.squeezed.mp4). Uso: .venv/bin/python tools/unsqueeze.py <video.mp4>"""
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analytics.squeeze import plan, rewrite  # noqa: E402

video = Path(sys.argv[1])
segs, info = plan(video)
if info["inset_share"] < 0.02:
    print(json.dumps(dict(info, applied=False))); sys.exit(0)
tmp = video.with_suffix(".unsq.mp4")
rewrite(video, segs, tmp)
shutil.move(str(video), str(video.with_suffix(".squeezed.mp4")))
shutil.move(str(tmp), str(video))
print(json.dumps(dict(info, applied=True, windows=sorted({tuple(s[2]) for s in segs if s[2]}))))
