import numpy as np
from infrared.pipeline import grayscale_baseline


def test_neutral_and_shape():
    rgb = np.repeat(np.array([[[0.0], [.5], [1.0]]]), 3, axis=-1)
    np.testing.assert_allclose(grayscale_baseline(rgb), [[0, .5, 1]], atol=1e-7)
