"""Local screening. No output is published without a positive pass."""
import math

VERSION = 'clothed-v1'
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
