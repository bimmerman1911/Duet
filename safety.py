"""Local screening. No output is published without a positive pass."""
import math

VERSION = 'face-v2'
MODEL = 'Falconsai/nsfw_image_detection'

def passes(scores):
    return len(scores)==2 and all(math.isfinite(x) and 0<=x<0.05 for x in scores)

class Screen:
    def __init__(self):
        from transformers import AutoImageProcessor, AutoModelForImageClassification
        self.processor=AutoImageProcessor.from_pretrained(MODEL)
        self.model=AutoModelForImageClassification.from_pretrained(
            MODEL, use_safetensors=True).eval()
        self.index=int(self.model.config.label2id['nsfw'])

    def accepts(self,image):
        if image.getbbox() is None:
            return False
        # Check the whole frame and a lower crop separately to catch exposed torsos.
        w,h=image.size
        lower=image.crop((0,h//3,w,h))
        inputs=self.processor(images=[image,lower],return_tensors='pt')
        probs=self.model(**inputs).logits.softmax(dim=-1)[:,self.index]
        return passes(probs.tolist())

def face_bounds(size, faces, eyes):
    """Require one large face and aligned eyes. Never extend below its box."""
    if len(faces)!=1:
        return None
    width,height=size
    x,y,w,h=map(int,faces[0])
    if w<width*.34 or h<height*.25 or not .85<w/h<1.18:
        return None
    if abs(x+w/2-width/2)>.22*width or y+h/2>.65*height:
        return None
    centers=[((int(a)+int(c)/2)/w,(int(b)+int(d)/2)/h) for a,b,c,d in eyes]
    if not any(.1<lx<.47 and .53<rx<.9 and .24<rx-lx<.65
               and .18<ly<.56 and .18<ry<.56 and abs(ly-ry)<.12
               for lx,ly in centers for rx,ry in centers):
        return None
    return (max(0,x-int(.13*w)),max(0,y-int(.4*h)),
            min(width,x+w+int(.13*w)),min(height,y+h))

class FaceCrop:
    def __init__(self):
        import cv2
        self.faces=cv2.CascadeClassifier(cv2.data.haarcascades+'haarcascade_frontalface_default.xml')
        self.eyes=cv2.CascadeClassifier(cv2.data.haarcascades+'haarcascade_eye_tree_eyeglasses.xml')
        if self.faces.empty() or self.eyes.empty():
            raise RuntimeError('Face screening unavailable. Reinstall opencv-python-headless.')

    def __call__(self,image):
        import cv2
        import numpy as np
        gray=cv2.equalizeHist(np.asarray(image.convert('L')))
        faces=self.faces.detectMultiScale(gray,1.08,6,minSize=(72,72))
        if len(faces)!=1:
            return None
        x,y,w,h=map(int,faces[0])
        eyes=self.eyes.detectMultiScale(gray[y:y+int(.65*h),x:x+w],1.06,4,
                                       minSize=(w//10,h//10))
        bounds=face_bounds(image.size,faces,eyes)
        return image.crop(bounds) if bounds else None
