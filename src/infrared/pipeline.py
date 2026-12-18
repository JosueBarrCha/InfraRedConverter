"""Visible-light baseline; deliberately not labeled NIR."""
import numpy as np


def grayscale_baseline(rgb):
    """Convert normalized sRGB to display-encoded grayscale."""
    rgb = np.asarray(rgb, dtype=np.float64)
    if rgb.ndim < 1 or rgb.shape[-1] != 3 or not np.all(np.isfinite(rgb)) or np.any((rgb < 0) | (rgb > 1)):
        raise ValueError("Expected normalized sRGB")
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    y = linear @ np.array([0.2126, 0.7152, 0.0722])
    return np.clip(np.where(y <= 0.0031308, 12.92 * y, 1.055 * y ** (1 / 2.4) - 0.055), 0, 1)
