"""Produce local synthetic portraits and visual embeddings."""
from portraits import available
from photography import direction, load_pipeline, settings
import os
import argparse, json, time, uuid
from pathlib import Path

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--device',choices=['cpu','xpu'],default='xpu')
    p.add_argument('--count',type=int,default=2)
    p.add_argument('--gender',choices=['women','men','both'],default='both')
    p.add_argument('--age',type=int,default=35,choices=range(25,81))
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--from-pick',help='Portrait ID to refine')
    p.add_argument('--max-age',type=int,choices=range(25,81))
    p.add_argument('--quality',choices=['fast','photo'],default='photo')
    p.add_argument('--generation',type=int,default=1)
    a=p.parse_args()
    if a.max_age and a.max_age<a.age:
        p.error('Invalid age range')
    base=None
    if a.from_pick:
        if len(a.from_pick)!=32 or not a.from_pick.isalnum():
            p.error('Invalid ID')
        path=Path(os.getenv('DUET_INPUT','data'))/a.from_pick
        if not available(path):
            p.error('Portrait unavailable')
        from PIL import Image
        base=Image.open(path.with_suffix('.jpg')).convert('RGB')
        meta=json.loads(path.with_suffix('.json').read_text())
        a.age,a.gender=meta['age'],meta['gender']
    import torch
    import random
    from transformers import CLIPModel, CLIPProcessor
    if a.device=='xpu':
        if not torch.xpu.is_available():
            raise SystemExit('Intel XPU unavailable. Check drivers and PyTorch XPU installation.')
        print(torch.xpu.get_device_name(0))
    model='openai/clip-vit-base-patch32'
    encoder=CLIPModel.from_pretrained(model,use_safetensors=True).eval()
    processor=CLIPProcessor.from_pretrained(model)
    pipe=load_pipeline(a.quality,a.device).to(a.device)
    original=pipe
    if base is not None:
        from diffusers import AutoPipelineForImage2Image
        pipe=AutoPipelineForImage2Image.from_pipe(pipe)
    pipe.enable_attention_slicing()
    root=Path(os.getenv('DUET_OUTPUT','data'))
    root.mkdir(exist_ok=True)
    print('GENERATING',flush=True)
    with torch.inference_mode():
        for i in range(a.count):
            seed=a.seed+i
            rng=random.Random(seed)
            age=rng.randint(a.age,a.max_age or a.age)
            g=['women','men'][i%2] if a.gender=='both' else a.gender
            prompt=direction(a.seed,i,g,age)
            t=time.perf_counter()
            explore=base is not None and i in (4,10)
            options=settings(a.quality,None if explore else base)
            if base is not None and not explore:
                options['strength']=max(.33,.61-.055*(a.generation-1))
                if a.quality=='fast':
                    options['num_inference_steps']=6
            render=original if explore else pipe
            img=render(prompt,**options,
                     generator=torch.Generator(device='cpu').manual_seed(seed)).images[0]
            print(seed,round(time.perf_counter()-t,3),'seconds',flush=True)
            w,h=img.size
            crop=img.crop((w//6,h//8,5*w//6,h//8+2*w//3))
            pixels=processor(images=crop,return_tensors='pt').pixel_values
            vec=encoder.visual_projection(encoder.vision_model(pixel_values=pixels).pooler_output)[0]
            key=uuid.uuid4().hex
            img.save(root/(key+'.jpg'),quality=94)
            record=dict(id=key,quality=a.quality,prompt=prompt,age=age,gender=g,seed=seed,features=(vec/vec.norm()).tolist())
            tmp=root/(key+'.tmp')
            tmp.write_text(json.dumps(record))
            tmp.replace(root/(key+'.json'))
            print('READY',key,flush=True)
if __name__=='__main__':
    main()
