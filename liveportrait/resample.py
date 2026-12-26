"""Compatibility for torch builds missing the XPU 3D grid sampler."""
from torch.nn import functional as F


def grid_sample(volume, grid, *, align_corners):
    try:
        return F.grid_sample(volume, grid, align_corners=align_corners)
    except (NotImplementedError, RuntimeError):
        if volume.device.type != 'xpu':
            raise
    sampled = F.grid_sample(volume.cpu(), grid.cpu(), align_corners=align_corners)
    return sampled.to(volume.device)
