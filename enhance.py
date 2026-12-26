"""Small Real-ESRGAN postprocessor for LivePortrait frames only.

Adapted from xinntao/Real-ESRGAN v0.3.0, realesrgan/archs/srvgg_arch.py.
See licenses/Real-ESRGAN.txt for the BSD 3-Clause license.
"""
import hashlib
from pathlib import Path
import sys

import numpy as np
from PIL import Image

SIZE = 768
STRENGTH = .40
MODEL = 'realesr-general-x4v3.pth'
URL = 'https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/' + MODEL
SHA256 = '8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292'


def load_model(status):
    import torch
    from torch import nn

    path = Path(torch.hub.get_dir()) / 'checkpoints' / MODEL
    if not path.is_file():
        status('Downloading Real-ESRGAN General x4v3')
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(URL, str(path), hash_prefix=SHA256)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError(f'Unexpected model checksum at {path}')
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    weights = checkpoint.get('params_ema', checkpoint.get('params', checkpoint))

    # SRVGGNetCompact predicts an RGB residual at 4x resolution.
    layers = [nn.Conv2d(3, 64, 3, padding=1), nn.PReLU(64)]
    for _ in range(32):
        layers.extend([nn.Conv2d(64, 64, 3, padding=1), nn.PReLU(64)])
    layers.extend([nn.Conv2d(64, 48, 3, padding=1), nn.PixelShuffle(4)])
    network = nn.Sequential(*layers)
    network.load_state_dict({k.removeprefix('body.'): v for k, v in weights.items()})
    return network.eval()


def blend(source, enhanced):
    def resize(image):
        return image.resize((SIZE, SIZE), Image.Resampling.LANCZOS)
    return Image.blend(resize(source), resize(enhanced), STRENGTH)


class Enhancer:
    def __init__(self, device, status):
        self.device = device
        self.status = status
        self.model = load_model(status)

    def _run(self, image):
        import torch
        from torch.nn import functional as F
        rgb = torch.from_numpy(np.array(image, dtype=np.float32) / 255)
        x = rgb.permute(2, 0, 1).unsqueeze(0).contiguous().to(self.device)
        self.model.to(self.device)
        result = self.model(x) + F.interpolate(x, scale_factor=4, mode='nearest')
        pixels = result[0].permute(1, 2, 0).cpu().numpy()
        if not np.isfinite(pixels).all():
            raise RuntimeError('Invalid Real-ESRGAN output')
        return Image.fromarray((pixels.clip(0, 1) * 255).round().astype(np.uint8))

    def __call__(self, image):
        try:
            return blend(image, self._run(image))
        except RuntimeError as exc:
            if not self.device.startswith('xpu'):
                raise
            print(f'Real-ESRGAN switching to CPU: {exc}', file=sys.stderr)
        self.device = 'cpu'
        self.status('Enhancing on CPU')
        return blend(image, self._run(image))
