"""Generate optional, screened views of a Duet portrait in an isolated worker."""
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image

from enhance import Enhancer, SIZE
from portrait_motion import Animator, OUTPUT_SIZE, POSES
from safety import Screen, VERSION

NATIVE_CACHE = f'liveportrait-{OUTPUT_SIZE}-v1-' + VERSION
CACHE = f'liveportrait-esrgan-{SIZE}-v1-' + VERSION


def face_box(size, face):
    """Square crop around the detected head, with room for modest turns."""
    w,h=size
    x,y,fw,fh=face[:4]
    side=min(w,h,round(1.95*max(fw,fh)))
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


def thumbnail(image):
    return np.asarray(image.resize((64,64),Image.Resampling.BOX),dtype=np.float32)


def passes(image, reference, faces, screen):
    if not screen.accepts(image):
        return False
    candidate = faces.locate(image)
    if candidate is None:
        return False
    similarity = float(candidate[1] @ reference)
    return np.isfinite(similarity) and similarity >= .36


def save_view(image, dest):
    tmp = dest.with_suffix('.tmp')
    image.save(tmp, format='JPEG', quality=96, subsampling=0)
    tmp.replace(dest)


def render(folder, reference, faces, screen, make_animator, enhance):
    """Reuse old views and publish only checked frames, one at a time."""
    animator = None
    seen = []
    for i in range(len(POSES)):
        dest = folder/f'{i}.jpg'
        if dest.exists():
            with Image.open(dest) as cached:
                seen.append(thumbnail(cached))
    for i, (name, pose) in enumerate(POSES):
        dest = folder/f'{i}.jpg'
        if dest.exists():
            continue
        fallback = folder/f'{i}.base.jpg'
        old = folder.parent/NATIVE_CACHE/dest.name
        cached = fallback if fallback.is_file() else old
        for attempt, strength in enumerate((1., .75, .5), 1):
            if attempt == 1 and cached.is_file():
                with Image.open(cached) as source:
                    img = source.convert('RGB')
            else:
                if animator is None:
                    animator = make_animator()
                status(f'{name} · {animator.device.upper()} · attempt {attempt} of 3')
                img = animator.draw(pose, strength)
            if not passes(img, reference, faces, screen):
                fallback.unlink(missing_ok=True)
                continue
            small = thumbnail(img)
            if any(np.abs(small-other).mean() < 1. for other in seen):
                fallback.unlink(missing_ok=True)
                continue
            seen.append(small)
            enhanced = None
            if enhance is not None:
                status(f'{name} · Enhancing with Real-ESRGAN')
                try:
                    enhanced = enhance(img)
                except (RuntimeError, ValueError, MemoryError) as error:
                    print(f'Enhancement failed: {error}', file=sys.stderr)
                    enhance = None
            if enhanced is not None and passes(enhanced, reference, faces, screen):
                save_view(enhanced, dest)
                fallback.unlink(missing_ok=True)
            else:
                # Keep the verified native frame available and retry enhancement
                # on the next visit without repeatedly recompressing it.
                if cached != fallback or attempt > 1:
                    save_view(img, fallback)
            break


def main(folder):
    import torch
    if not (folder/'source.jpg').exists():
        raise SystemExit('Missing Duet portrait')
    device=os.getenv('DUET_VIEWS_DEVICE') or os.getenv('DUET_DEVICE','xpu')
    if device.startswith('xpu') and not torch.xpu.is_available():
        device='cpu'
    status('Finding the face')
    faces=Faces()
    with Image.open(folder/'source.jpg') as image:
        result=faces.locate(image)
    if result is None:
        status('Could not isolate one clear face. Try another portrait.')
        raise SystemExit(2)
    crop,reference=result
    with torch.inference_mode():
        status('Loading content checks')
        screen=Screen()
        status('Loading Real-ESRGAN')
        try:
            enhance = Enhancer(device, status)
        except Exception as error:
            print(f'Real-ESRGAN unavailable: {error}', file=sys.stderr)
            status('Using native views · Real-ESRGAN unavailable')
            enhance = None
        render(folder, reference, faces, screen, lambda: Animator(crop,device,status), enhance)


if __name__=='__main__':
    try:
        main(Path(sys.argv[1]))
    except ModuleNotFoundError as e:
        if e.name=='cv2':
            status('Install opencv-python-headless in your Duet environment, then retry.')
            raise SystemExit(2)
        raise
