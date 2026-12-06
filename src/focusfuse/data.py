from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import gaussian_filter, zoom


def read(source):
    with Image.open(source) as im:
        return np.asarray(ImageOps.exif_transpose(im).convert("RGB"), dtype=np.float32) / 255


def pairs(target, rng):
    h, w = target.shape[:2]
    grid = rng.normal(size=(5, 5))
    field = zoom(grid, (h / 5, w / 5), order=3)
    mask = np.clip((field - np.quantile(field, rng.uniform(.3, .7))) * 6 + .5, 0, 1)
    mask = mask.astype("float32")[..., None]
    blur = gaussian_filter(target, (rng.uniform(1.6, 4),) * 2 + (0,))
    return mask * target + (1-mask)*blur, (1-mask)*target + mask*blur, mask


def scenes(split):
    paths = sorted(Path("data/raw/bsds500").glob(f"**/images/{split}/*.jpg"))
    expected = {"train": 200, "val": 100, "test": 200}[split]
    if len(paths) != expected:
        raise ValueError(f"Expected {expected} {split} scenes, found {len(paths)}. See data/README.md.")
    return paths
