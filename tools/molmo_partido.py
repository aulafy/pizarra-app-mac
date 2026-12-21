"""Prueba C18 con pesos Molmo3 nativos y un recorte de 301 cuadros a 896 × 504."""
import json
from pathlib import Path
import traceback
import cv2
import numpy as np
from PIL import Image
import torch

YELLOW = "the soccer player in a yellow shirt and blue shorts closest to the camera"
TRACK = "Track " + YELLOW + " in the first frame throughout the video."
TACTIC = ("Describe the soccer play in this video in chronological order. Which team has the ball, "
          "what changes around midfield and what does the opposing team do? "
          "Identify one visible tactical adjustment. State uncertainty. No invented numbers.")
DEPTH = [(398,219),(440,159),(331,106)]


def read_clip(path):
    v = cv2.VideoCapture(str(path))
    fps = v.get(5)
    frames = np.stack([cv2.cvtColor(v.read()[1],cv2.COLOR_BGR2RGB) for _ in range(301)])
    v.release()
    assert frames.shape == (301,504,896,3)
    return frames,fps


def inputs_for(p, frames, fps, question, index=None, points=None):
    msg = [{'role':'user','content':[{'type':'video'}, {'type':'text','text':question}]}]
    if index is None:
        text = p.apply_chat_template(msg,tokenize=False,add_generation_prompt=True)
        meta = dict(total_num_frames=len(frames),fps=fps,height=504,width=896,duration=len(frames)/fps)
        return p(text=[text],videos=[frames],video_metadata=[meta],return_tensors='pt',return_metadata=True)
    msg[0]['content'][0] = dict(type='image',image=Image.fromarray(frames[index]))
    if points:
        msg[0]['content'].append(dict(type='points',coordinates=[dict(mm_ix=0,x=x,y=y) for x,y in points]))
    return p.apply_chat_template(msg,tokenize=True,add_generation_prompt=True,return_dict=True,return_tensors='pt')


@torch.inference_mode()
def run(model,p,frames,fps,out,name,question,index=None,points=None,limit=220):
    print(name,flush=True)
    batch = inputs_for(p,frames,fps,question,index,points)
    meta = batch.pop('video_metadata',None)
    batch = batch.to(model.device)
    pred = model.generate(**batch,max_new_tokens=limit,do_sample=False,return_dict_in_generate=True)
    ids = pred.sequences[:,batch['input_ids'].shape[1]:]
    text = p.decode(ids[0],skip_special_tokens=True)
    print(text[:600],flush=True)
    result = dict(prompt=question,frame=None if index is None else index+2300,
                  samples=meta[0].frames_indices.tolist() if meta else None,text=text,elements=[])
    if pred.grounding is not None:
        elements = p.post_process_grounding(ids,pred.grounding,batch,target_sizes=[[(504,896)]],video_metadata=meta)[0]
        for j,element in enumerate(elements):
            row = {}
            for k,value in element.items():
                if k=='masks':
                    row[k]=[]
                    for n,m in enumerate(value):
                        path = out/f'{name}_{j}_{n}.png'
                        cv2.imwrite(str(path),np.uint8(m.cpu().numpy())*255)
                        row[k].append(path.name)
                else:
                    row[k]=value.cpu().tolist() if torch.is_tensor(value) else value
            result['elements'].append(row)
    (out/f'{name}.json').write_text(json.dumps(result,ensure_ascii=False))
    print(str(result['elements'])[:350],flush=True)


def evaluate(model,p,out):
    frames,fps = read_clip(out/'clip.mp4')
    for args in [('seg2400','Segment '+YELLOW+'.',100),
                 ('depth','How far are these points from the camera? ',100,DEPTH),
                 ('track',TRACK,None,None,512),('tactic',TACTIC),
                 ('seg2300','Segment '+YELLOW+'.',0),('seg2600','Segment '+YELLOW+'.',300),
                 ('depth2300','How far are these points from the camera? ',0,[(401,185),(198,151),(116,112)]),
                 ('depth2600','How far are these points from the camera? ',300,[(738,218),(485,168),(285,113)]),
                 ('white','Track the soccer player wearing a white jersey with the number 10.',None,None,512)]:
        try:
            run(model,p,frames,fps,out,*args)
        except Exception:
            traceback.print_exc()
        torch.mps.empty_cache()


if __name__ == '__main__':
    import sys
    from transformers import AutoModelForImageTextToText,AutoProcessor
    root,out = map(Path,sys.argv[1:])
    processor = AutoProcessor.from_pretrained(root,local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(root,local_files_only=True,
        use_kernels=False,dtype=torch.bfloat16,attn_implementation='eager').eval().to('mps')
    evaluate(model,processor,out)
