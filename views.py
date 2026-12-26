"""Generate optional, screened views of a Duet portrait in an isolated worker."""
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image

from portrait_motion import Animator, OUTPUT_SIZE, POSES
from safety import Screen, VERSION

CACHE = f'liveportrait-{OUTPUT_SIZE}-v1-' + VERSION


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


def render(folder,reference,faces,screen,animator):
    """Only publish screened, matched views. Resume incomplete sets in place."""
    seen=[]
    for i in range(len(POSES)):
        dest=folder/f'{i}.jpg'
        if dest.exists():
            with Image.open(dest) as cached:
                seen.append(thumbnail(cached))
    for i,(name,pose) in enumerate(POSES):
        dest=folder/f'{i}.jpg'
        if dest.exists():
            continue
        for attempt,strength in enumerate((1.,.75,.5),1):
            status(f'{name} · {animator.device.upper()} · attempt {attempt} of 3')
            img=animator.draw(pose,strength)
            if not screen.accepts(img):
                continue
            candidate=faces.locate(img)
            if candidate is None:
                continue
            similarity=float(candidate[1] @ reference)
            if not np.isfinite(similarity) or similarity<.36:
                continue
            # A very high identity match is desirable. Reject repeated images
            # by their pixels instead of penalising the same face.
            small=thumbnail(img)
            if any(np.abs(small-other).mean()<1. for other in seen):
                continue
            tmp=folder/f'{i}.tmp'
            img.save(tmp,format='JPEG',quality=94)
            tmp.replace(dest)
            seen.append(small)
            break


def main(folder):
    import torch
    if not (folder/'source.jpg').exists():
        raise SystemExit('Missing Duet portrait')
    device=os.getenv('DUET_VIEWS_DEVICE') or os.getenv('DUET_DEVICE','xpu')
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
        animator=Animator(crop,device,status)
        render(folder,reference,faces,screen,animator)


if __name__=='__main__':
    try:
        main(Path(sys.argv[1]))
    except ModuleNotFoundError as e:
        if e.name=='cv2':
            status('Install opencv-python-headless in your Duet environment, then retry.')
            raise SystemExit(2)
        raise
