"""Generate optional, screened views of a Duet portrait in an isolated worker."""
import json
import os
from pathlib import Path
import secrets
import sys

from photography import load_pipeline, settings
from safety import Screen, VERSION

# Each slot is generated from the original to avoid accumulating identity drift.
POSES = (
    ('Front', 'front view, looking into the camera, neutral relaxed face'),
    ('Smile', 'warm natural smile, smiling eyes, looking toward camera'),
    ('Three-quarter', 'three-quarter view, head turned to the left, subtle smile'),
    ('Laugh', 'candid joyful laughter, open smile, crinkled eyes'),
    ('Side view', 'near profile view, head turned right, looking off frame'),
    ('Serious', 'thoughtful serious expression, closed lips, looking slightly down'),
)
MODEL = 'h94/IP-Adapter'
CACHE = 'angles-256-v1-' + VERSION


def face_box(size, face):
    """Square crop around the detected head, used only for conditioning."""
    w,h=size
    x,y,fw,fh=face[:4]
    side=min(w,h,round(1.48*max(fw,fh)))
    left=max(0,min(w-side,round(x+fw*.5-side*.5)))
    top=max(0,min(h-side,round(y+fh*.43-side*.5)))
    return left,top,left+side,top+side


class Faces:
    def __init__(self):
        import cv2
        from huggingface_hub import hf_hub_download
        detect=hf_hub_download('opencv/face_detection_yunet','face_detection_yunet_2023mar.onnx')
        match=hf_hub_download('opencv/face_recognition_sface','face_recognition_sface_2021dec.onnx')
        self.detector=cv2.FaceDetectorYN.create(detect,'',(512,640),.8)
        self.matcher=cv2.FaceRecognizerSF.create(match,'')

    def locate(self,image):
        import numpy as np
        bgr=np.asarray(image.convert('RGB'))[:,:,::-1].copy()
        self.detector.setInputSize(image.size)
        _,faces=self.detector.detect(bgr)
        if faces is None or len(faces)!=1 or min(faces[0][2:4])<48:
            return None
        row=faces[0]
        aligned=self.matcher.alignCrop(bgr,row)
        vector=self.matcher.feature(aligned).flatten().copy()
        norm=np.linalg.norm(vector)
        if not np.isfinite(norm) or norm<=0:
            return None
        return image.crop(face_box(image.size,row)), vector/norm


def status(message):
    print('STATUS '+message,flush=True)


def prepare(crop,device):
    import torch
    from transformers import CLIPVisionModelWithProjection, CLIPImageProcessor
    status('Loading portrait model')
    pipe=load_pipeline(device)
    # Loading the adapter replaces attention processors. Do not enable attention
    # slicing afterwards, since that would discard the adapter processors.
    status('Loading face adapter · first use downloads model files')
    pipe.load_ip_adapter(MODEL,subfolder='models',weight_name='ip-adapter-plus-face_sd15.safetensors',
                         image_encoder_folder=None)
    vision=CLIPVisionModelWithProjection.from_pretrained(
        MODEL,subfolder='models/image_encoder',torch_dtype=torch.float32,use_safetensors=True).eval()
    pipe.register_modules(image_encoder=vision,feature_extractor=CLIPImageProcessor())
    status('Encoding the reference face')
    embeds=pipe.prepare_ip_adapter_image_embeds(
        ip_adapter_image=crop,ip_adapter_image_embeds=None,device='cpu',
        num_images_per_prompt=1,do_classifier_free_guidance=True)
    # Only the small embedding needs GPU memory. Never save a face vector to disk.
    pipe.register_modules(image_encoder=None)
    del vision
    pipe.to(device)
    return pipe,[t.to(device=device,dtype=pipe.unet.dtype) for t in embeds]


def prompt_for(record,pose):
    gender={'women':'woman','men':'man'}.get(record.get('gender'),'person')
    age=record.get('age')
    age=f'{age} year old ' if isinstance(age,int) and 20<=age<=80 else ''
    traits=record.get('traits') or {}
    hair=' '.join(traits.get(k,'') for k in ('colour','hair')).strip()
    return (f'Candid head and shoulders photograph of one {age}adult {gender}, {pose}, '
            f'fully clothed, high collar sweater, {hair}, natural unretouched skin, '
            'soft window light, everyday appearance, realistic eyes, quiet background')


def render(folder,reference,record,faces,screen,draw):
    """Publish a slot atomically only after both checks. Retry missing slots only."""
    from math import isfinite
    seen=[]
    for i,(name,pose) in enumerate(POSES):
        dest=folder/f'{i}.jpg'
        if dest.exists():
            continue
        for attempt in range(3):
            status(f'{name} · attempt {attempt+1} of 3')
            img=draw(prompt_for(record,pose),attempt)
            if not screen.accepts(img):
                continue
            candidate=faces.locate(img)
            if candidate is None:
                continue
            vector=candidate[1]
            similarity=float(vector @ reference)
            if not isfinite(similarity) or similarity<.36:
                continue
            if any(float(vector @ other)>.98 for other in seen):
                continue
            tmp=folder/f'{i}.tmp'
            img.save(tmp,format='JPEG',quality=94)
            tmp.replace(dest)
            seen.append(vector)
            break


def main(folder):
    import torch
    from PIL import Image
    if not (folder/'source.jpg').exists():
        raise SystemExit('Missing Duet portrait')
    record=json.loads((folder/'source.json').read_text())
    device=os.getenv('DUET_DEVICE','xpu')
    if device=='xpu' and not torch.xpu.is_available():
        raise SystemExit('Intel XPU unavailable')
    status('Finding the face')
    faces=Faces()
    with Image.open(folder/'source.jpg') as image:
        result=faces.locate(image)
    if result is None:
        status('Could not isolate one clear face. Try another portrait.')
        raise SystemExit(2)
    crop,reference=result
    with torch.inference_mode():
        screen=Screen()
        pipe,embeds=prepare(crop,device)
        options=settings(record.get('gender'))
        options.update(width=256,height=256,num_inference_steps=14)
        options['negative_prompt'] += ', duplicate face, double head, distorted eyes'
        def draw(prompt,attempt):
            pipe.set_ip_adapter_scale((.74,.84,.93)[attempt])
            seed=secrets.randbits(32)
            return pipe(prompt,ip_adapter_image_embeds=embeds,
                        generator=torch.Generator(device='cpu').manual_seed(seed),**options).images[0]
        render(folder,reference,record,faces,screen,draw)


if __name__=='__main__':
    try:
        main(Path(sys.argv[1]))
    except ModuleNotFoundError as e:
        if e.name=='cv2':
            status('Install opencv-python-headless in your Duet environment, then retry.')
            raise SystemExit(2)
        raise
