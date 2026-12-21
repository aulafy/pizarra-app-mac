"""Entrena RF-DETR Medium (Apache 2.0) como detector de personas con las teselas de tools/st2_a_coco.py.
Pensado para el OMEN (RTX 4060, 8 GB): lote 4 × acumulación 4, resolución 704 (las teselas ya son de 704 px).

Uso (en el OMEN): C:\\pizarra\\venv\\Scripts\\python tools\\entrenar_rfdetr.py --datos datasets\\st2_coco
                  --pesos C:\\pizarra\\pesos\\rf-detr-medium.pth --salida C:\\pizarra\\runs\\rfdetr_st2 [--epocas 12]
Pesos de partida: los oficiales de Roboflow (medium_coco, MD5 7223f764a87b863f02eb8d52bf0ce2ee), revisados antes de cargar.
"""
from __future__ import annotations

import argparse


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datos", required=True); ap.add_argument("--pesos", required=True); ap.add_argument("--salida", required=True)
    ap.add_argument("--epocas", type=int, default=12); ap.add_argument("--lote", type=int, default=4)
    ap.add_argument("--acum", type=int, default=4); ap.add_argument("--res", type=int, default=704)
    a = ap.parse_args()
    from rfdetr import RFDETRMedium
    m = RFDETRMedium(pretrain_weights=a.pesos, resolution=a.res)
    m.train(dataset_dir=a.datos, epochs=a.epocas, batch_size=a.lote, grad_accum_steps=a.acum, lr=1e-4,
            output_dir=a.salida, early_stopping=True)


if __name__ == "__main__":
    main()
