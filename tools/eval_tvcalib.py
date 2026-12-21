"""Experimento aislado de TVCalib sobre fotogramas, sin modificar análisis ni calibraciones.

Preparación: clonar https://github.com/MM4SPA/tvcalib con submódulos en external/tvcalib;
instalar kornia==0.6.3 y descargar el checkpoint oficial donde indica su README.
Ejemplo: .venv/bin/python tools/eval_tvcalib.py CLIP --frames 0 3332
El código y pesos son de terceros; revisar sus licencias antes de distribuirlos o integrarlos.
"""
import argparse
import json
import random
import sys
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('clip')
    parser.add_argument('--frames', type=int, nargs='+', required=True)
    parser.add_argument('--repo', type=Path, default=ROOT / 'external/tvcalib')
    parser.add_argument('--steps', type=int, default=2000)
    parser.add_argument('--seed', type=int, default=10)
    args = parser.parse_args()
    if args.steps < 2 or any(f < 0 for f in args.frames):
        parser.error('Los fotogramas deben ser no negativos y steps debe ser al menos 2')
    repo = args.repo.resolve()
    checkpoint = repo / 'data/segment_localization/train_59.pt'
    if not checkpoint.exists():
        parser.error(f'Falta el checkpoint oficial: {checkpoint}')
    sys.path.insert(0, str(repo))
    import cv2
    import numpy as np
    import torch
    from PIL import Image
    from torchvision import transforms as T
    from torchvision.models.segmentation import deeplabv3_resnet101
    from SoccerNet.Evaluation.utils_calibration import SoccerPitch
    # Compatibilidad para este experimento con PyTorch moderno. La clase usada por
    # TVCalib solo necesita nn.Module; no se usan funciones de entrenamiento Lightning.
    six = types.ModuleType('torch._six'); six.string_classes = (str, bytes)
    sys.modules.setdefault('torch._six', six)
    lightning = types.ModuleType('pytorch_lightning')
    lightning.LightningModule = torch.nn.Module
    lightning.seed_everything = lambda seed, workers: torch.manual_seed(seed)
    sys.modules.setdefault('pytorch_lightning', lightning)
    from tvcalib.module import TVCalibModule
    from tvcalib.cam_distr.tv_main_center import get_cam_distr
    from tvcalib.inference import InferenceDatasetCalibration
    from tvcalib.sncalib_dataset import custom_list_collate
    from tvcalib.utils.objects_3d import SoccerPitchLineCircleSegments, SoccerPitchSNCircleCentralSplit
    from sn_segmentation.src.custom_extremities import generate_class_synthesis, get_line_extremities
    from analytics.profile import from_meta
    from analytics.calib_check import score_frame
    from tools.overlay import draw_overlay

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    meta = json.loads((ROOT / 'output' / args.clip / 'meta.json').read_text())
    pitch = from_meta(meta)
    if abs(meta['width'] / meta['height'] - 16 / 9) > .01:
        parser.error('Esta prueba usa una segmentación configurada para imágenes 16:9')
    if pitch.format != 'f11' or pitch.layout != 'own' or (pitch.length, pitch.width) != (105, 68):
        parser.error('Experimento limitado al modelo de campo F11 105 × 68 m propio de TVCalib')
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    model = deeplabv3_resnet101(num_classes=len(SoccerPitch.lines_classes) + 1,
                               aux_loss=True, weights_backbone=None)
    # Solo usar el checkpoint oficial de confianza: torch.load puede ejecutar código.
    weights = torch.load(checkpoint, map_location='cpu', weights_only=False)
    model.load_state_dict(weights['model'], strict=False)
    model.to(device).eval()
    transform = T.Compose([T.Resize(256), T.ToTensor(),
                           T.Normalize(mean=[.485, .456, .406], std=[.229, .224, .225])])
    cap = cv2.VideoCapture(str(ROOT / 'uploads' / f'{args.clip}.mp4'))
    images, points = [], []
    for frame in args.frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
        ok, img = cap.read()
        if not ok:
            raise RuntimeError(f'No se pudo leer el fotograma {frame}')
        images.append(img)
        x = transform(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))).unsqueeze(0).to(device)
        with torch.no_grad():
            mask = model(x)['out'].argmax(1).cpu().numpy()[0].astype(np.uint8)
        skeleton = generate_class_synthesis(mask, radius=4)
        points.append(get_line_extremities(skeleton, maxdist=30, width=455, height=256,
                                           num_points_lines=4, num_points_circles=8))
        print(f'fotograma {frame}: {len(points[-1])} clases de líneas', flush=True)
    cap.release()
    del model
    h, w = images[0].shape[:2]
    obj = SoccerPitchLineCircleSegments(device=device, base_field=SoccerPitchSNCircleCentralSplit())
    dataset = InferenceDatasetCalibration(points, w, h, obj)
    loader = torch.utils.data.DataLoader(dataset, batch_size=len(images), collate_fn=custom_list_collate)
    model = TVCalibModule(obj, get_cam_distr(1.96, len(images), 1), None, (h, w),
                          args.steps, device, tqdm_kwqargs={'disable': True})
    start = time.time()
    batch = next(iter(loader))
    loss, cam, _ = model.self_optim_batch(batch)
    homs = cam.get_homography_raster().detach().cpu().numpy()
    losses = loss['loss_ndc_total'].detach().cpu().numpy().ravel()
    dest = ROOT / 'output' / args.clip / 'tvcalib_experiment'
    dest.mkdir(parents=True, exist_ok=True)
    results = []
    for f, img, H, fit_loss in zip(args.frames, images, homs, losses):
        # SoccerNet usa origen en el centro; Pizarra, en una esquina.
        H = np.array([[1, 0, 52.5], [0, 1, 34], [0, 0, 1.]]) @ H
        score = score_frame(img, H, pitch)
        cv2.imwrite(str(dest / f'{f:08d}.jpg'), draw_overlay(img, H, pitch))
        results.append(dict(frame=f, score=score, loss=float(fit_loss), H=H.tolist()))
        print(f'fotograma {f}: control de líneas={score}', flush=True)
    (dest / 'results.json').write_text(json.dumps(dict(experimental=True, steps=args.steps, seed=args.seed,
        seconds=round(time.time()-start, 2), frames=results), indent=2))
    print(f'Resultados experimentales: {dest}')


if __name__ == '__main__':
    main()
