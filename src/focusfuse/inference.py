import torch
from .device import device
from .model import FusionNet
from .baselines import weight


def tensor(image):
    return torch.from_numpy(image.copy()).permute(2, 0, 1)


def load(path):
    model = FusionNet()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model"])
    return model.to(device()).eval()


@torch.inference_mode()
def fuse(a, b, method, model=None):
    if a.shape != b.shape:
        raise ValueError("Choose two images with identical dimensions after EXIF rotation.")
    if method == "FusionNet":
        target = next(model.parameters()).device
        result, mask = model(tensor(a)[None].to(target), tensor(b)[None].to(target))
        return result[0].permute(1, 2, 0).cpu().numpy(), mask[0, 0].cpu().numpy()
    mask = weight(a, b, method)
    return mask[..., None]*a + (1-mask[..., None])*b, mask
