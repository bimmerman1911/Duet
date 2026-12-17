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

def direction(seed, index, gender, age):
    parts=[]
    for j, choices in enumerate(OPTIONS):
        values=choices.split('|')
        cycle,pos=divmod(index,len(values))
        random.Random(f'{seed}-{j}-{cycle}').shuffle(values)
        parts.append(values[pos])
    shape,skin,eyes,nose,color,hair,mood,scene,clothes,detail,pose=parts
    subject='woman' if gender=='women' else 'man'
    if gender=='men':
        hair+=random.Random(seed+index).choice([', trimmed beard',', stubble',', clean shaven',''])
    return (f'Unretouched candid snapshot of one {age} year old adult {subject}, '
            f'bare face without makeup, natural skin texture, {detail}, '
            f'tight face close-up, fully clothed in a {clothes}, {mood}, {scene}, '
            f'{shape}, {skin}, {eyes}, {nose}, {color} {hair}, {pose}')

def load_pipeline(quality, device):
    import torch
    from diffusers import AutoPipelineForText2Image
    dtype=torch.float16 if device=='xpu' else torch.float32
    if quality=='fast':
        options={'variant':'fp16'} if device=='xpu' else {}
        return AutoPipelineForText2Image.from_pretrained(
            'stabilityai/sd-turbo',use_safetensors=True,torch_dtype=dtype,**options)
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

def settings(quality,base):
    if quality=='fast':
        args=dict(num_inference_steps=4,guidance_scale=0.0)
    else:
        args=dict(num_inference_steps=22,guidance_scale=5.5,
                  negative_prompt=('makeup, lipstick, eyeliner, mascara, false lashes, '
                                   'fashion model, glamour photography, studio lighting, '
                                   'airbrushed, beauty filter, plastic skin, CGI, cartoon, '
                                   'blurry, group, watermark, child, teenager, nudity'))
    if base is not None:
        args.update(image=base,strength=.55)
    else:
        args.update(width=512,height=640 if quality=='photo' else 512)
    return args
