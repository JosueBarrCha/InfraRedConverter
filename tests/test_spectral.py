import numpy as np
import pytest
from infrared.spectral import integrate_response


def test_constant_response():
    assert integrate_response([700, 750, 900], [2]*3, [.5]*3, [1]*3, [1]*3) == pytest.approx(200)


def test_batch_and_blocked_filter():
    result = integrate_response([700, 800], [1, 1], [[.2, .2], [.8, .8]], [1, 1], [1, 1])
    np.testing.assert_allclose(result, [20, 80])
    assert integrate_response([700, 800], [1, 1], [1, 1], [0, 0], [1, 1]) == 0


@pytest.mark.parametrize("w", [[800, 700], [700, 700], [700, float("nan")]])
def test_invalid_grid(w):
    with pytest.raises(ValueError):
        integrate_response(w, [1, 1], [1, 1], [1, 1], [1, 1])


def test_invalid_reflectance():
    with pytest.raises(ValueError):
        integrate_response([700, 800], [1, 1], [1, 2], [1, 1], [1, 1])
