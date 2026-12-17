"""Produce local synthetic portraits and visual embeddings."""
from portraits import available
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
    from diffusers import AutoPipelineForText2Image
    from transformers import CLIPModel, CLIPProcessor
    if a.device=='xpu':
        if not torch.xpu.is_available():
            raise SystemExit('Intel XPU unavailable. Check drivers and PyTorch XPU installation.')
        print(torch.xpu.get_device_name(0))
    model='openai/clip-vit-base-patch32'
    encoder=CLIPModel.from_pretrained(model,use_safetensors=True).eval()
    processor=CLIPProcessor.from_pretrained(model)
    options=dict(variant='fp16',torch_dtype=torch.float16) if a.device=='xpu' else dict(torch_dtype=torch.float32)
    pipe=AutoPipelineForText2Image.from_pretrained('stabilityai/sd-turbo',use_safetensors=True,**options).to(a.device)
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
            subject='woman' if g=='women' else 'man'
            traits=', '.join(rng.choice(s.split('|')) for s in [
                'oval face|angular face|round face|high cheekbones',
                'light complexion|medium complexion|deep complexion|olive complexion',
                'black|dark brown|auburn|blond|chestnut',
                'curly hair|short hair|wavy hair|straight hair'])
            prompt=f'photographic headshot of one {age} year old adult {subject}, {traits}, facing camera, natural skin texture, soft daylight, gray studio background, plain shirt'
            t=time.perf_counter()
            kwargs=dict(image=base,strength=.55,num_inference_steps=4) if base is not None else dict(num_inference_steps=2)
            img=pipe(prompt,**kwargs,guidance_scale=0.0,
                     generator=torch.Generator(device='cpu').manual_seed(seed)).images[0]
            print(seed,round(time.perf_counter()-t,3),'seconds',flush=True)
            pixels=processor(images=img,return_tensors='pt').pixel_values
            vec=encoder.visual_projection(encoder.vision_model(pixel_values=pixels).pooler_output)[0]
            key=uuid.uuid4().hex
            img.save(root/(key+'.jpg'),quality=94)
            record=dict(id=key,age=age,gender=g,seed=seed,features=(vec/vec.norm()).tolist())
            tmp=root/(key+'.tmp')
            tmp.write_text(json.dumps(record))
            tmp.replace(root/(key+'.json'))
            print('READY',key,flush=True)
if __name__=='__main__':
    main()
