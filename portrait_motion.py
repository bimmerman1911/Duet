"""Drive a single LivePortrait source with six small, independent edits."""
from dataclasses import dataclass
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class Motion:
    yaw: float = 0
    pitch: float = 0
    roll: float = 0
    smile: float = 0
    jaw: float = 0
    brow: float = 0


# The encoder consumes 256 px. The decoder's final PixelShuffle already
# reconstructs a 512 px frame, which we can keep without another inference.
OUTPUT_SIZE = 512

POSES = (
    ('Left turn', Motion(yaw=18)),
    ('Right turn', Motion(yaw=-18)),
    ('Looking up', Motion(pitch=-12)),
    ('Smile', Motion(smile=.65)),
    ('Laugh', Motion(smile=1, jaw=16, roll=3, pitch=-4)),
    ('Serious', Motion(smile=-.27, brow=4, pitch=4)),
)


def degrees(logits):
    """LivePortrait predicts a distribution over 66 bins spaced 3° apart."""
    bins = logits.reshape(66)
    weights = np.exp(bins - bins.max())
    return float(weights @ np.arange(66) / weights.sum() * 3 - 97.5)


def rotation(pitch, yaw, roll):
    x, y, z = np.deg2rad([pitch, yaw, roll])
    sx, sy, sz = np.sin([x, y, z])
    cx, cy, cz = np.cos([x, y, z])
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return (rz @ ry @ rx).T


def turn(angle, delta):
    # Taper movement further toward a profile without snapping an already
    # turned face back to the centre.
    if not delta:
        return angle
    remaining = max(0, 32 - np.sign(delta) * angle)
    return angle + np.sign(delta) * min(abs(delta), remaining)


def keypoints(info, edit=Motion(), strength=1.0):
    """Transform the original 21 points using the upstream retargeting controls."""
    pitch, yaw, roll = (degrees(info[k]) for k in ('pitch', 'yaw', 'roll'))
    matrix = rotation(turn(pitch, edit.pitch * strength),
                      turn(yaw, edit.yaw * strength), roll + edit.roll * strength)
    exp = info['exp'].reshape(21, 3).copy()
    smile, jaw, brow = (v * strength for v in (edit.smile, edit.jaw, edit.brow))
    exp[20, 1] -= .01 * smile
    exp[14, 1] -= .02 * smile
    exp[17, 1] += .0065 * smile - .0001 * jaw
    exp[17, 2] += .003 * smile
    exp[[13, 16], 1] -= .00275 * smile
    exp[[3, 7], 1] -= .0035 * smile
    exp[19, 1] += .001 * jaw
    exp[19, 2] += .0001 * jaw
    exp[1, :2] += np.array([-brow, brow]) * .001
    exp[2, :2] += np.array([brow, -brow]) * .001

    points = info['scale'].item() * (info['kp'].reshape(21, 3) @ matrix + exp)
    points[:, :2] += info['t'].reshape(3)[:2]
    return points[None].astype(np.float32)


def load_models(status):
    import torch
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import LocalEntryNotFoundError
    from liveportrait.appearance_feature_extractor import AppearanceFeatureExtractor
    from liveportrait.motion_extractor import MotionExtractor
    from liveportrait.spade_generator import SPADEDecoder
    from liveportrait.stitching_retargeting_network import StitchingRetargetingNetwork
    from liveportrait.warping_network import WarpingNetwork

    params = json.loads((Path(__file__).parent / 'liveportrait/models.json').read_text())
    models = {}
    definitions = (
        ('appearance_feature_extractor', AppearanceFeatureExtractor),
        ('motion_extractor', MotionExtractor),
        ('warping_module', WarpingNetwork),
        ('spade_generator', SPADEDecoder),
        ('stitching_retargeting_module', StitchingRetargetingNetwork),
    )
    for n, (name, network) in enumerate(definitions, 1):
        progress = f'LivePortrait {n}/{len(definitions)}'
        status(f'Loading {progress}')
        stitch = name == 'stitching_retargeting_module'
        folder = 'retargeting_models' if stitch else 'base_models'
        filename = f'liveportrait/{folder}/{name}.pth'
        try:
            path = hf_hub_download('KlingTeam/LivePortrait', filename, local_files_only=True)
        except LocalEntryNotFoundError:
            status(f'Downloading {progress} · {name.replace("_", " ")}')
            path = hf_hub_download('KlingTeam/LivePortrait', filename)
        weights = torch.load(path, map_location='cpu', weights_only=True)
        config = params[name + '_params']
        if stitch:
            weights = weights['retarget_shoulder']
            config = config['stitching']
        model = network(**config)
        model.load_state_dict({k.removeprefix('module.'): v for k, v in weights.items()})
        models[name] = model.eval()
        del weights
    return models


class Animator:
    def __init__(self, crop, device, status):
        import torch
        self.status = status
        self.models = load_models(status)
        rgb = crop.convert('RGB').resize((256, 256), Image.Resampling.LANCZOS)
        self.image = torch.from_numpy(np.array(rgb, dtype=np.float32) / 255)
        self.image = self.image.permute(2, 0, 1).unsqueeze(0).contiguous()
        if device.startswith('xpu') and not torch.xpu.is_available():
            device = 'cpu'
        self.device = device
        self._with_fallback()

    def _with_fallback(self, edit=None, strength=1.0):
        try:
            if edit is None:
                return self._encode()
            return self._draw(edit, strength)
        except (RuntimeError, NotImplementedError) as error:
            if not self.device.startswith('xpu'):
                raise
            print(f'LivePortrait XPU failed, switching to CPU: {error}', file=sys.stderr)
        self.status('Switching LivePortrait to CPU')
        self.device = 'cpu'
        self._encode()
        if edit is not None:
            return self._draw(edit, strength)

    def _encode(self):
        import torch
        self.status(f'Reading facial features on {self.device.upper()}')
        for network in self.models.values():
            network.to(self.device)
        image = self.image.to(self.device)
        motion = self.models['motion_extractor'](image)
        self.info = {k: v.float().cpu().numpy() for k, v in motion.items()}
        self.source = torch.from_numpy(keypoints(self.info)).to(self.device)
        self.features = self.models['appearance_feature_extractor'](image)

    def _draw(self, edit, strength):
        import torch
        target = torch.from_numpy(keypoints(self.info, edit, strength)).to(self.device)
        pair = torch.cat([self.source.flatten(1), target.flatten(1)], dim=1)
        adjustment = self.models['stitching_retargeting_module'](pair)
        target += adjustment[:, :63].reshape(1, 21, 3)
        target[:, :, :2] += adjustment[:, None, 63:]
        warped = self.models['warping_module'](
            self.features, kp_source=self.source, kp_driving=target)
        rgb = self.models['spade_generator'](feature=warped['out'])[0]
        pixels = rgb.permute(1, 2, 0).float().cpu().numpy()
        if not np.isfinite(pixels).all():
            raise RuntimeError('LivePortrait produced invalid pixel values')
        return Image.fromarray((pixels.clip(0, 1) * 255).astype(np.uint8))

    def draw(self, edit, strength):
        return self._with_fallback(edit, strength)
