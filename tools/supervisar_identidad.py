"""Revisión de propuestas de continuidad en un análisis de Pizarra."""
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
import torch

PROMPT = ("Two strips of four crops each separated by a white line. Left: one soccer player before "
          "a tracking break. Right: candidate after it. Compare jersey, shorts, boots, jersey number "
          "if legible, and distinctive kit details. Answer SAME if likely the same player, DIFFERENT "
          "for incompatible evidence, UNCLEAR otherwise. Return only one word.")


@torch.inference_mode()
def review(model,processor,out):
    events = json.loads((out/'events.json').read_text())
    for k,event in enumerate(events):
        dest=out/f'vote{k}.json'
        if dest.exists():
            continue
        with Image.open(out/f'p{k}.jpg') as im:
            msg=[dict(role='user',content=[dict(type='image',image=im.convert('RGB')),dict(type='text',text=PROMPT)])]
            x=processor.apply_chat_template(msg,tokenize=True,add_generation_prompt=True,
                return_dict=True,return_tensors='pt').to(model.device)
        y=model.generate(**x,max_new_tokens=8,do_sample=False)
        answer=processor.decode(y[0,x['input_ids'].shape[1]:],skip_special_tokens=True).strip()
        print(k,answer,flush=True)
        dest.write_text(json.dumps(dict(event=event,answer=answer)))
        del x,y
        torch.mps.empty_cache()


@torch.inference_mode()
def read_numbers(model,processor,out):
    for path in sorted(out.glob('num*.jpg')):
        with Image.open(path) as im:
            msg=[dict(role='user',content=[dict(type='image',image=im.convert('RGB')),
                dict(type='text',text='Four views of one soccer player wearing white. Which number is printed on the back of the white shirt? Answer only with the number or UNKNOWN.')])]
            x=processor.apply_chat_template(msg,tokenize=True,add_generation_prompt=True,
                return_dict=True,return_tensors='pt').to(model.device)
        y=model.generate(**x,max_new_tokens=8,do_sample=False)
        answer=processor.decode(y[0,x['input_ids'].shape[1]:],skip_special_tokens=True).strip()
        print(path.name,answer,flush=True)
        path.with_suffix('.txt').write_text(answer)
        del x,y
        torch.mps.empty_cache()


def crossing_video(video, event, ids, seeded=False):
    _,i,j,a,g,*_=event
    cap=cv2.VideoCapture(str(video))
    b=ids[i][a]
    left=int(np.clip((b[0]+b[2])/2-260,0,1400))
    top=int(np.clip((b[1]+b[3])/2-150,0,780))
    sample=list(sorted(ids[i])[-7:])+list(sorted(ids[j])[:9])
    if seeded:
        b=ids[i][sample[0]]
        # Only the previous track supplies the initial target. Never mark later frames.
        left=int(np.clip((b[0]+b[2])/2-448,0,1024))
        top=int(np.clip((b[1]+b[3])/2-252,0,576))
    ims=[]
    cap.set(1,sample[0])
    for f in range(sample[0],sample[-1]+1):
        ok,im=cap.read()
        if not ok:
            raise OSError(f)
        if f in sample:
            if seeded and f==sample[0]:
                cv2.rectangle(im,tuple(b[:2]-5),tuple(b[2:]+5),(0,0,255),3)
            h,w=(504,896) if seeded else (300,520)
            ims.append(cv2.cvtColor(im[top:top+h,left:left+w],cv2.COLOR_BGR2RGB))
    cap.release()
    return np.stack(ims),sample,left,top


def crossing_review(model,processor,data,video,out,seeded=False):
    from identidad_intervalos import players
    from molmo_partido import run
    ids=players(data,8991)
    events=json.loads((out/'events.json').read_text())
    for k,e in enumerate(events):
        if e[0]!='cross':
            continue
        ims,frames,x,y=crossing_video(video,e,ids,seeded)
        if seeded:
            (out/f'initial{k}.json').write_text(json.dumps(dict(frames=frames,x=x,y=y)))
            prompt='Track the soccer player wearing white inside the red rectangle in the first frame throughout the video.'
            run(model,processor,ims,2.,out,f'seeded{k}',prompt,limit=250)
            continue
        (out/f'crop{k}.json').write_text(json.dumps(dict(frames=frames,x=x,y=y,scale_x=520/896,scale_y=300/504)))
        kit={'A':'white','B':'yellow'}[data['tracks'][e[1]]['team']]
        prompt=f'Track the soccer player wearing {kit} closest to the center of the image in the first frame.'
        run(model,processor,ims,2.,out,f'track{k}',prompt,limit=250)


def seeded_review(model,processor,data,video,out):
    crossing_review(model,processor,data,video,out,seeded=True)


if __name__=='__main__':
    import sys
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from identidad_intervalos import prepare,resolve
    root,video,analysis,selection,out=map(Path,sys.argv[1:])
    data=json.loads(analysis.read_text())
    prepare(data,video,out,json.loads(selection.read_text()))
    processor=AutoProcessor.from_pretrained(root,local_files_only=True)
    model=AutoModelForImageTextToText.from_pretrained(root,local_files_only=True,
        use_kernels=False,dtype=torch.bfloat16,attn_implementation='eager').eval().to('mps')
    read_numbers(model,processor,out)
    review(model,processor,out)
    crossing_review(model,processor,data,video,out)
    seeded_review(model,processor,data,video,out)
    (out/'report.json').write_text(json.dumps(resolve(data,out),indent=2))
