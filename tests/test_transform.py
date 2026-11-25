"""Test on the affine transformations."""

import numpy as np
import pytest
from helpers import USE_GPU
from numpy.testing import assert_allclose

from snake.core.transform import apply_affine, apply_affine4d

NEW_SHAPES = [(20, 20, 20), (10, 10, 10), (5, 5, 5)]


def make_affine(kind: str, seed: int) -> np.ndarray:
    affine = np.eye(4, dtype=np.float32)
    if kind == "random":
        affine[:3, :] = np.random.default_rng(seed).random((3, 4))
    return affine


@pytest.fixture(params=["identity", "random"])
def old_affine(request):
    return make_affine(request.param, seed=1)


@pytest.fixture(params=["identity", "random"])
def new_affine(request):
    return make_affine(request.param, seed=2)


@pytest.fixture
def base_array():
    return np.random.default_rng(0).random((5, 20, 20, 20))


@pytest.mark.parametrize("new_shape", NEW_SHAPES)
@pytest.mark.parametrize("use_gpu", USE_GPU)
def test_affine_4d(new_affine, old_affine, base_array, new_shape, use_gpu):
    """Test that apply_affine4d works like a loop of apply_affine."""
    from4D = apply_affine4d(
        base_array, old_affine, new_affine, new_shape=new_shape, use_gpu=use_gpu
    )

    for i in range(base_array.shape[0]):
        assert_allclose(
            apply_affine(
                base_array[i], old_affine, new_affine, new_shape, use_gpu=use_gpu
            ),
            from4D[i],
        )


@pytest.mark.gpu
@pytest.mark.parametrize("new_shape", NEW_SHAPES)
def test_affine_gpu(new_affine, old_affine, base_array, new_shape):
    """Test that gpu and cpu affine computations are equivalent."""
    from_cpu = apply_affine(
        base_array[0], old_affine, new_affine, new_shape, use_gpu=False
    )
    from_gpu = apply_affine(
        base_array[0], old_affine, new_affine, new_shape, use_gpu=True
    )
    assert_allclose(from_cpu, from_gpu)
