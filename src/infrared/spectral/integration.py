"""Integrate spectral curves on a common wavelength grid."""
import numpy as np


def integrate_response(wavelength_nm, irradiance, reflectance, transmission, sensitivity):
    """Return relative response; all curves share the last-axis wavelength grid.

    Sensitivity must include any photon-energy conversion required by the
    chosen irradiance units. No exposure or tone mapping is applied.
    """
    w = np.asarray(wavelength_nm, dtype=np.float64)
    if w.ndim != 1 or w.size < 2 or not np.all(np.isfinite(w)) or np.any(np.diff(w) <= 0) or np.any(w <= 0):
        raise ValueError("Wavelengths must be positive, finite and strictly increasing")
    curves = [np.asarray(c, dtype=np.float64) for c in (irradiance, reflectance, transmission, sensitivity)]
    for i, c in enumerate(curves):
        if c.ndim == 0 or c.shape[-1] != w.size or not np.all(np.isfinite(c)) or np.any(c < 0):
            raise ValueError("Invalid spectral curve")
        if i in (1, 2) and np.any(c > 1):
            raise ValueError("Reflectance and transmission must be in [0, 1]")
    product = curves[0] * curves[1] * curves[2] * curves[3]
    return np.sum((product[..., 1:] + product[..., :-1]) * np.diff(w) / 2, axis=-1)
