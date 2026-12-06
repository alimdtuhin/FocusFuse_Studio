import numpy as np
from scipy.ndimage import gaussian_filter, laplace


def sharpness(image):
    gray = image @ np.array([.299, .587, .114], dtype=np.float32)
    return gaussian_filter(abs(laplace(gray)), 2)


def weight(a, b, method):
    if method == "Average":
        return np.full(a.shape[:2], .5, dtype=np.float32)
    if method != "Local sharpness":
        raise ValueError("Unknown baseline")
    difference = sharpness(a) - sharpness(b)
    return gaussian_filter((np.sign(difference) + 1) / 2, 1.2)
