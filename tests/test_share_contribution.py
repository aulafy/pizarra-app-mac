"""S-18 · «Compartir para mejorar Pizarra»: el paquete no lleva nombres, equipos ni el id del partido, y difumina cabezas."""
import json
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import share_contribution as S  # noqa: E402

MID = "p20261201_100000_ab12"
SECRETOS = ["Rayo Vallecano", "Getafe", "Iñaki", MID, "Campo de Vallecas"]


def test_paquete_anonimo():
    ff = shutil.which("ffmpeg")
    if not ff:
        return
    antes = S.ROOT
    with tempfile.TemporaryDirectory() as t:
        t = Path(t); S.ROOT = t
        (t / "web/data").mkdir(parents=True); (t / "uploads").mkdir(); (t / "output" / MID).mkdir(parents=True)
        subprocess.run([ff, "-v", "error", "-f", "lavfi", "-i", "testsrc=size=1280x720:rate=10", "-t", "3",
                        "-pix_fmt", "yuv420p", str(t / "uploads/v.mp4")], check=True)
        n = 30
        caja = [0, 300.0, 200.0, 400.0, 500.0, 0.9]
        boxes = [[[i % 4] + caja[1:] for i in range(4)] for _ in range(n)]
        d = dict(meta=dict(width=1280, height=720, fps=10, video_path="uploads/v.mp4", title="Rayo Vallecano – Getafe",
                           venue="Campo de Vallecas", date="2026-12-01", profile={"format": "f11"}),
                 tracks=[dict(label=f"A{i}", team="A", name="Iñaki", role="player") for i in range(4)],
                 boxes=boxes, ball=[None] * n, teams={"A": {"name": "Rayo Vallecano"}, "B": {"name": "Getafe"}})
        (t / "web/data" / f"{MID}.json").write_text(json.dumps(d, ensure_ascii=False))
        try:
            zp = S.build(MID, n=5, out_dir=t / "salida")
        finally:
            S.ROOT = antes
        assert zp.parent == t / "salida" and MID not in zp.name
        with zipfile.ZipFile(zp) as z:
            texto = "".join(z.read(x).decode("utf-8", "ignore") for x in z.namelist() if not x.startswith("images/"))
            imgs = [x for x in z.namelist() if x.startswith("images/")]
            assert len(imgs) == 5 and len(json.loads(z.read("labels.json"))) == 5
            for s in SECRETOS:
                assert s not in texto, s
            img = cv2.imdecode(np.frombuffer(z.read(imgs[0]), np.uint8), cv2.IMREAD_COLOR)
        assert img.shape[1] == S.WIDTH
        # la cabeza (parte alta del recuadro) sale difuminada: mucho menos detalle que el resto del cuerpo
        s = S.WIDTH / 1280
        cab = img[int(205 * s):int(260 * s), int(310 * s):int(390 * s)]
        cuerpo = img[int(380 * s):int(480 * s), int(310 * s):int(390 * s)]
        assert cv2.Laplacian(cab, cv2.CV_64F).var() < 0.5 * cv2.Laplacian(cuerpo, cv2.CV_64F).var()
