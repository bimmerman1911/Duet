"""Reproducible portrait direction. Rotate each visual attribute independently."""
import random

OPTIONS = [
    'broad jaw|heart-shaped face|long face|round cheeks|prominent cheekbones|soft oval face|square face',
    'deep brown skin|olive complexion|fair freckled skin|warm brown skin|light tan skin|dark skin|rosy complexion',
    'almond eyes|deep-set eyes|wide-set eyes|hooded eyelids|round eyes|arched brows|thick eyebrows',
    'wide nose|aquiline nose|rounded nose|straight nose|prominent nose|small nose',
    'dark brown|auburn|black|sandy blond|chestnut|copper',
    'loose curls|short textured hair|messy waves|straight hair|tight curls|braids|swept-back hair',
    'warm smile|thoughtful gaze|mid laugh|subtle grin|relaxed expression|curious glance|half smile',
    'cafe window light|sunlit courtyard|overcast beach|shaded garden|warm bookstore|city street at dusk|bright kitchen|autumn park',
    'buttoned denim shirt|high collar linen shirt|crewneck sweater|zipped jacket|dark turtleneck|high neck pullover',
    'faint smile lines|flyaway hairs|natural eyebrows|light freckles|subtle facial asymmetry|visible pores|faint under-eye shadows|everyday glasses',
    'eye contact|slight head tilt|gentle three-quarter angle|looking just past camera'
]

def inherited_traits(prompt, seed, slot, streak):
    """Reuse only named visual traits. Never reuse pixels or camera settings."""
    interval = 3 if streak == 0 else 2 if streak == 1 else 0
    if not interval or slot % interval == 1:
        return {}
    fields = {item.strip() for item in prompt.split(',')}
    traits = {}
    for j in range(4):
        for value in OPTIONS[j].split('|'):
            if value in fields:
                traits[j] = value
    for field in fields:
        for color in OPTIONS[4].split('|'):
            if field.startswith(color+' ') and field[len(color)+1:] in OPTIONS[5].split('|'):
                traits[4], traits[5] = color, field[len(color)+1:]
    rng=random.Random(f'{seed}-{slot}-inherit')
    count=min(len(traits), 2 if streak else 2+slot%2)
    return {j:traits[j] for j in rng.sample(list(traits),count)}

MOODS = {
    'sweet': ('gentle friendly smile', 'warm caring eyes'),
    'sexy': ('confident lingering gaze', 'subtle flirtatious smile'),
    'happy': ('joyful open smile', 'laughing eyes'),
    'mysterious': ('enigmatic half smile', 'quiet intense gaze'),
    'playful': ('mischievous grin', 'teasing raised eyebrow'),
    'confident': ('assured expression', 'steady direct gaze'),
    'thoughtful': ('reflective expression', 'pensive gaze'),
    'relaxed': ('easy smile', 'calm unposed expression'),
}

# A shuffled mix for each 12 accepted portraits, including refinement batches.
# These are art-direction choices, not estimates of population prevalence.
BUILD_GROUPS = (
    ('slim, narrow waist and lean arms',
     'lean, small frame and thin shoulders'),
    ('average build, straight waist',
     'medium build, soft waistline',
     'slightly overweight, rounded belly',
     'stocky, broad torso and thick arms'),
    ('fat, wide waist and large belly',
     'heavyset, thick arms and full cheeks',
     'very plus-size, broad waist and soft double chin',
     'very fat, large round belly and thick upper arms',
     'large heavy build, broad midsection and thick arms',
     'plus-size, soft full waist and round cheeks'),
)
BUILDS = sum(BUILD_GROUPS, ())

# Use the same slot and weight group for learning, with descriptions that
# condition the whole upper body in men's portraits.
MEN_BUILDS = dict(zip(BUILDS, (
    'slim male frame, lean arms',
    'lean male build, slender shoulders',
    'average male build, straight torso',
    'medium male build, soft waist',
    'overweight man, rounded belly',
    'stocky male build, wide shoulders',
    'fat man, broad waist and large belly',
    'heavyset man, thick arms and wide torso',
    'large male frame, soft belly and double chin',
    'very fat man, round belly and thick arms',
    'heavy male build, broad midsection',
    'big man, full waist and round cheeks',
), strict=True))

MENSWEAR = (
    'buttoned oxford shirt', 'heavy cotton overshirt', 'crewneck sweatshirt',
    'zipped bomber jacket', 'denim work shirt', 'wool sweater',
)


def build_for(seed, slot):
    # Each six includes one slim, two midrange and three fuller builds.
    # Shuffle each pair to avoid tying build to gender in Everyone mode.
    cycle, position = divmod(slot, len(BUILDS))
    rng = random.Random(f'build-{seed}-{cycle}')
    slim,medium,full = [rng.sample(group,len(group)) for group in BUILD_GROUPS]
    mix = []
    for item in slim:
        others = [item,medium.pop(),medium.pop()]
        rng.shuffle(others)
        for other in others:
            mix.extend(rng.sample([full.pop(),other],2))
    return mix[position]

def direction(seed, index, gender, age, inherited=None, expression=None, slot=None, retry=None):
    parts=[]
    for j, choices in enumerate(OPTIONS):
        values=choices.split('|')
        cycle,pos=divmod(index,len(values))
        random.Random(f'{seed}-{j}-{cycle}').shuffle(values)
        parts.append((inherited or {}).get(j,values[pos]))
    shape,skin,eyes,nose,color,hair,mood,scene,clothes,detail,pose=parts
    build=build_for(seed,index if slot is None else slot)
    if expression:
        mood=random.Random(seed+index).choice(MOODS[expression])
    if retry=='content':
        clothes='high neck sweater with long sleeves'
    if gender=='men':
        # Condition the torso and clothing before facial details. A failed
        # body match calls for a different cut of clothing, not more stubble.
        rng=random.Random(seed+index)
        grooming=rng.choice(('light stubble', 'trimmed beard', 'clean shaven', 'clean shaven'))
        if retry=='match':
            grooming=rng.choice(('short beard', 'visible stubble', 'trimmed moustache'))
        if retry=='body':
            clothes=rng.choice(('buttoned canvas work jacket','loose denim overshirt'))
        elif retry!='content':
            clothes=rng.choice(MENSWEAR)
        return (f'Candid waist-up photo of one {age} year old adult man, '
                f'{MEN_BUILDS[build]}, masculine torso, '
                f"fully clothed in a straight-cut men's {clothes}, "
                f'{grooming}, {mood}, {shape}, {eyes}, {nose}, {color} {hair}, '
                f'{skin}, natural skin, {detail}, {scene}, {pose}')
    return (f'Candid waist-up photo of one {age} year old adult woman, {build}, '
            f'fully clothed in a {clothes}, waist and both arms visible, '
            f'{mood}, {shape}, {eyes}, {nose}, {color} {hair}, {skin}, '
            f'bare face without makeup, natural skin, {detail}, {scene}, {pose}')

def fit_prompt(tokenizer, prompt):
    """Keep whole phrases within the active encoder's budget, including BOS/EOS."""
    def fits(text):
        return len(tokenizer.encode(text, truncation=False, verbose=False)) <= tokenizer.model_max_length

    # Drop redundant directions first. Keep age, clothing, build, and the
    # learned features ahead of optional scene details and styling.
    for phrase in ('waist and both arms visible', 'natural skin', 'studio lighting',
                   'glamour photography', 'beauty filter', 'fashion model'):
        if ', '+phrase in prompt:
            if fits(prompt):
                return prompt
            prompt=prompt.replace(', '+phrase, '')
    while not fits(prompt):
        if ', ' not in prompt:
            raise ValueError('Portrait description does not fit the text encoder')
        prompt=prompt.rsplit(', ',1)[0]
    return prompt


def load_pipeline(device):
    import torch
    dtype=torch.float16 if device=='xpu' else torch.float32
    from diffusers import AutoencoderKL, StableDiffusionPipeline, DPMSolverMultistepScheduler
    from huggingface_hub import hf_hub_download
    checkpoint=hf_hub_download('SG161222/Realistic_Vision_V6.0_B1_noVAE',
                               'Realistic_Vision_V6.0_NV_B1_fp16.safetensors')
    vae=AutoencoderKL.from_pretrained('stabilityai/sd-vae-ft-mse',
                                      use_safetensors=True,torch_dtype=dtype)
    pipe=StableDiffusionPipeline.from_single_file(
        checkpoint,config='stable-diffusion-v1-5/stable-diffusion-v1-5',
        vae=vae,torch_dtype=dtype,use_safetensors=True)
    pipe.scheduler=DPMSolverMultistepScheduler.from_config(
        pipe.scheduler.config,algorithm_type='dpmsolver++',use_karras_sigmas=True)
    return pipe

def settings(gender=None, fuller=False):
    avoid = ('child, teenager, nudity, bare chest, exposed breasts, cleavage, topless, '
             'lingerie, swimwear, shirtless, suggestive pose, low neckline, ')
    if gender:
        avoid += ('woman, female torso, hourglass figure, fitted blouse, '
                  if gender=='men' else 'man, male portrait, ')
    if fuller:
        avoid += 'skinny, thin arms, tiny waist, '
    return dict(width=512, height=640, num_inference_steps=22, guidance_scale=5.5,
                negative_prompt=avoid+('makeup, lipstick, eyeliner, mascara, false lashes, '
                                 'tight close-up, fashion model, glamour photography, studio lighting, '
                                 'airbrushed, beauty filter, plastic skin, CGI, cartoon, '
                                 'blurry, group, watermark'))
