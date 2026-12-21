"""C17. Una sola imagen por consulta. Sin acceso del modelo a controles ni predicciones."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

PROMPT = "Point to the intersection of the halfway line and the far touchline on this soccer pitch."


@torch.inference_mode()
def point(model, processor, image):
    messages = [{"role":"user","content":[{"type":"image","image":image},{"type":"text","text":PROMPT}]}]
    inputs = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
        return_dict=True, return_tensors="pt", processor_kwargs={"return_metadata":True})
    inputs.pop("video_metadata",None)
    inputs = inputs.to(model.device)
    output = model.generate(**inputs,max_new_tokens=64,do_sample=False,return_dict_in_generate=True)
    ids = output.sequences[:,inputs["input_ids"].shape[1]:]
    elements = processor.post_process_grounding(ids,output.grounding,inputs,
        target_sizes=[[(image.height,image.width)]])[0]
    return [xy for e in elements if e['type']=='points' for xy in e['points'].cpu().tolist()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('model','video','controls','output'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--device',default='mps')
    p = parser.parse_args()
    marks = json.loads(p.controls.read_text())
    cap = cv2.VideoCapture(str(p.video))
    if (cap.get(3),cap.get(4)) != (1920,1080):
        parser.error('Vídeo incompatible')
    processor = AutoProcessor.from_pretrained(p.model,local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(p.model,local_files_only=True,
        use_kernels=False,dtype=torch.bfloat16,attn_implementation="eager").eval().to(p.device)
    with p.output.open('x') as out:
        for key,mark in marks.items():
            cap.set(1,int(key))
            ok,frame = cap.read()
            if not ok:
                raise OSError(key)
            image = Image.fromarray(cv2.resize(frame,(896,504),interpolation=cv2.INTER_AREA)[:,:,::-1])
            pts = point(model,processor,image)
            result = dict(frame=int(key),points=pts)
            if len(pts)==1:
                xy = np.array(pts[0])
                if np.all((xy>=0)&(xy<[896,504])):
                    result['native_px'] = float(np.linalg.norm((xy+.5)*1920/896-.5-(np.array(mark)*2+.5)))
            line=json.dumps(result,allow_nan=False)
            print(line,file=out,flush=True)
            print(line,flush=True)
    cap.release()


if __name__ == '__main__':
    main()
