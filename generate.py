"""Produce local synthetic portraits and visual embeddings."""
from safety import Screen, VERSION
from portraits import available
from photography import MOODS, direction, fit_prompt, inherited_traits, load_pipeline, settings
import math
import os
import learning
import argparse, json, time, uuid
from pathlib import Path

MAX_TRIES = 12
REASONS = {
    'match': 'Unclear match for the selected gender',
    'body': 'Inconsistent upper body',
    'content': 'Content check failed',
    'similar': 'Too similar to a recent portrait',
}


def report(attempt, reason, step, steps):
    """Report rendering separately from accepted portraits."""
    print('PROGRESS', json.dumps(dict(attempt=attempt, limit=MAX_TRIES,
                                     reason=REASONS.get(reason, ''), step=step, steps=steps)),
          flush=True)


def matches(gender, men_score, women_score):
    # Relative CLIP similarity, not a calibrated probability.
    margin = men_score - women_score if gender == 'men' else women_score - men_score
    return margin >= 0.01


def mens_match(full, center, body):
    # Compare the clothed torso independently so a strong face match cannot
    # hide a clear disagreement. An ambiguous torso alone is not a veto.
    if not all(math.isfinite(x) for pair in (full, center, body) for x in pair):
        return 'match'
    portrait = [(a+b)/2 for a,b in zip(full,center)]
    if matches('women', *portrait):
        return 'match'
    if matches('women', *body):
        return 'body'
    if matches('men', *portrait):
        return None
    # Rescue borderline portraits only if both existing views favour the
    # request and including the torso reaches the same confidence margin.
    combined = [(a+b)/2 for a,b in zip(portrait,body)]
    if full[0]>full[1] and center[0]>center[1] and matches('men', *combined):
        return None
    return 'match'


PORTRAIT_LABELS = ('a photo of an adult {}', 'a close-up portrait of a {}',
                   'a headshot of one {}')
TORSO_LABELS = ('the clothed torso of a {}', 'a waist-up photo of a {} in a shirt',
                'the upper body of an adult {} wearing everyday clothes')


def text_vectors(processor, encoder, templates=PORTRAIT_LABELS):
    labels = [t.format(subject) for subject in ('man','woman') for t in templates]
    inputs = processor(text=labels, padding=True, return_tensors='pt')
    vectors = encoder.text_projection(encoder.text_model(**inputs).pooler_output)
    vectors = vectors / vectors.norm(dim=-1, keepdim=True)
    means = vectors.reshape(2,len(templates),-1).mean(dim=1)
    return means / means.norm(dim=-1, keepdim=True)


class Renderer:
    """Keep the pipeline's native attention path on Arc when supported."""
    def __init__(self, pipe, device):
        self.pipe = pipe
        self.sliced = device != 'xpu'
        if self.sliced:
            pipe.enable_attention_slicing()

    def __call__(self, prompt, options, seed):
        import torch
        def draw():
            generator = torch.Generator(device='cpu').manual_seed(seed)
            return self.pipe(prompt, generator=generator, **options).images[0]

        try:
            return draw()
        except (RuntimeError, NotImplementedError) as error:
            if self.sliced:
                raise
            message = str(error).lower()
            if not isinstance(error, NotImplementedError) and not any(
                    term in message for term in ('out of memory', 'attention', 'sdpa',
                                                'no available kernel', 'out of device memory')):
                raise
            print('Retrying with sliced attention:', error, flush=True)
        # Release failed tensors before repeating this seed. Keep the fallback
        # active for the rest of the worker to avoid paying for this twice.
        torch.xpu.empty_cache()
        self.pipe.enable_attention_slicing()
        self.sliced = True
        return draw()


def next_target(control, slot, idle_seconds=90):
    """Keep weights warm briefly, without rendering anything while the queue is full."""
    deadline=time.monotonic()+idle_seconds
    while True:
        target=json.loads(control.read_text())['target']
        if (control.parent/'.yield').exists():
            return slot
        if target>slot or time.monotonic()>=deadline:
            return target
        time.sleep(.2)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--device',choices=['cpu','xpu'],default='xpu')
    p.add_argument('--count',type=int,default=2)
    p.add_argument('--stream',action='store_true')
    p.add_argument('--offset',type=int,default=0)
    p.add_argument('--gender',choices=['women','men','both'],default='both')
    p.add_argument('--age',type=int,default=35,choices=range(20,81))
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--from-pick',help='Portrait ID to refine')
    p.add_argument('--max-age',type=int,choices=range(20,81))
    p.add_argument('--mood',action='append',choices=MOODS,default=[])
    p.add_argument('--streak',type=int,default=0)
    a=p.parse_args()
    if a.max_age and a.max_age<a.age:
        p.error('Invalid age range')
    meta=None
    if a.from_pick:
        if len(a.from_pick)!=32 or not a.from_pick.isalnum():
            p.error('Invalid ID')
        path=Path(os.getenv('DUET_INPUT','data'))/a.from_pick
        if not available(path):
            p.error('Portrait unavailable')
        meta=json.loads(path.with_suffix('.json').read_text())
        a.gender=meta['gender']
        if a.max_age is None:
            a.age=meta['age']
    import torch
    import random
    from transformers import CLIPModel, CLIPProcessor
    if a.device=='xpu':
        if not torch.xpu.is_available():
            raise SystemExit('Intel XPU unavailable. Check drivers and PyTorch XPU installation.')
        print(torch.xpu.get_device_name(0))
    screen=Screen()
    model='openai/clip-vit-base-patch32'
    encoder=CLIPModel.from_pretrained(model,use_safetensors=True).eval()
    processor=CLIPProcessor.from_pretrained(model)
    pipe=load_pipeline(a.device).to(a.device)
    render=Renderer(pipe,a.device)
    root=Path(os.getenv('DUET_OUTPUT','data'))
    root.mkdir(exist_ok=True)
    print('GENERATING',flush=True)
    with torch.inference_mode():
        labels=text_vectors(processor,encoder)
        if a.gender!='women':
            torso_labels=text_vectors(processor,encoder,TORSO_LABELS)
        previous=[torch.tensor(meta["features"])] if meta else []
        if (meta or a.stream) and a.offset:
            for path in root.glob('*.json'):
                if available(path):
                    try:
                        previous.append(torch.tensor(json.loads(path.read_text())['features']))
                    except FileNotFoundError:
                        # The server may have retired this comparison during startup.
                        continue
        # Reuse the loaded pipeline when a bad render extends the current batch.
        i=a.offset
        target=i+a.count
        attempt=-1
        retries=0
        reason=None
        while True:
            if a.stream and (root/'.yield').exists():
                break
            if i==target:
                control=root/'.learning'
                if not control.exists():
                    break
                target=(next_target(control,i) if a.stream else
                        json.loads(control.read_text()).get('target') or target)
                if i>=target:
                    break
            attempt+=1
            retries+=1
            if (a.stream and retries>MAX_TRIES) or (not a.stream and attempt >= 4*(target-a.offset)):
                if a.stream:
                    print('PAUSED', REASONS[reason], flush=True)
                raise SystemExit(f'Portrait screening limit reached: {i}/{target} saved')
            seed=a.seed+attempt
            rng=random.Random(seed)
            age=rng.randint(a.age,a.max_age or a.age)
            g=['women','men'][i%2] if a.gender=='both' else a.gender
            # Keep each requested mood through retries and alternate independently of gender.
            offset=i//(2*len(a.mood)) if a.mood and a.gender=='both' else 0
            mood=a.mood[(i+offset)%len(a.mood)] if a.mood else None
            state=learning.snapshot(root,i,meta is not None)
            traits,strategy=learning.plan(state,a.seed,attempt,i,mood)
            fields={j:traits[k] for k,j in learning.FIELDS.items()}
            if meta and not state.get('profile',{}).get('weights'):
                # Keep the original CLI and pre-upgrade fallback.
                inherited=inherited_traits(meta.get('prompt',''),a.seed,i,a.streak)
                fields.update(inherited)
                traits.update({k:fields[j] for k,j in learning.FIELDS.items()})
            prompt=direction(a.seed,attempt,g,age,fields,slot=i,retry=reason)
            prompt=fit_prompt(pipe.tokenizer,prompt)
            t=time.perf_counter()
            options=settings(g,fuller=traits['build']==learning.GROUPS[2])
            options['negative_prompt']=fit_prompt(pipe.tokenizer,options['negative_prompt'])
            if a.stream:
                steps=options['num_inference_steps']
                report(retries,reason,0,steps)
                def progress(pipe, step, timestep, tensors):
                    report(retries,reason,step+1,steps)
                    return tensors
                options['callback_on_step_end']=progress
            img=render(prompt,options,seed)
            print(seed,round(time.perf_counter()-t,3),'seconds',flush=True)
            if not screen.accepts(img):
                reason='content'
                print('Screened out portrait, retrying',i+1,flush=True)
                continue
            w,h=img.size
            crop=img.crop((w//6,h//8,5*w//6,h//8+2*w//3))
            regions=[img,crop]
            if g=='men':
                # Lower square of the waist-up composition. Batch it into the
                # same CLIP pass and keep the original preference vector.
                side=min(w,3*h//5)
                left=(w-side)//2
                regions.append(img.crop((left,h-side,left+side,h)))
            pixels=processor(images=regions,return_tensors='pt').pixel_values
            embeddings=encoder.visual_projection(encoder.vision_model(pixel_values=pixels).pooler_output)
            vectors=embeddings/embeddings.norm(dim=-1,keepdim=True)
            full,vec=vectors[:2]
            if g=='men':
                body_scores=(torso_labels @ vectors[2]).tolist()
                reason=mens_match((labels @ full).tolist(),(labels @ vec).tolist(),body_scores)
            else:
                reason=None if matches(g,*(labels @ ((full+vec)/2)).tolist()) else 'match'
            if reason:
                scores=body_scores if reason=='body' else (labels @ ((full+vec)/2)).tolist()
                print('Retrying portrait',i+1,g,reason,
                      f'men={scores[0]:.4f} women={scores[1]:.4f}',flush=True)
                continue
            if meta or a.stream:
                reference=state.get('reference')
                if (any(float(vec @ other) >= .96 for other in previous)
                        or (reference and float(vec @ torch.tensor(reference)) >= .96)):
                    reason='similar'
                    print('Retrying visually similar challenger',i+1,flush=True)
                    continue
                previous.append(vec.clone())
                if a.stream:
                    previous=previous[-12:]
            key=uuid.uuid4().hex
            img.save(root/(key+'.jpg'),quality=94)
            record=dict(screen=VERSION,id=key,traits=traits,strategy=strategy,
                        learned_at=state.get('profile',{}).get('votes',0),quality='photo',mood=mood,prompt=prompt,age=age,gender=g,seed=seed,features=(vec/vec.norm()).tolist())
            tmp=root/(key+'.tmp')
            tmp.write_text(json.dumps(record))
            tmp.replace(root/(key+'.json'))
            i+=1
            retries=0
            reason=None
            print('READY',key,flush=True)
if __name__=='__main__':
    main()
