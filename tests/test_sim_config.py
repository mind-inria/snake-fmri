"""Test on the simulation configuration objects."""

import numpy as np
import numpy.testing as npt
import pytest

from snake.core import FOVConfig

ZERO = (0, 0, 0)
SCALES = [(1, 1, 1), (2, 2, 2), (0.5, 0.5, 0.5), (1, 2, 3)]


def fov(angles=ZERO, offset=ZERO, res_mm=(1, 1, 1)):
    return {"angles": angles, "offset": offset, "res_mm": res_mm}


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param(fov(), id="standard"),
        *[
            pytest.param(fov(angles=a, res_mm=(3, 3, 3)), id=f"rotation{a}")
            for a in [(5, 0, 0), (0, 15, 0), (0, 0, 4), (3, 3, 0)]
        ],
        *[pytest.param(fov(res_mm=s), id=f"scaling{s}") for s in SCALES],
        *[pytest.param(fov(offset=o), id=f"offset{o}") for o in SCALES],
    ],
)
def test_fov_affine(kwargs):
    fov_config = FOVConfig(size=(192, 192, 128), **kwargs)
    fov2 = FOVConfig.from_affine(fov_config.affine, fov_config.size)
    npt.assert_allclose(fov_config.angles, fov2.angles, atol=1e-8)
    npt.assert_allclose(fov_config.offset, fov2.offset)
    npt.assert_allclose(fov_config.res_mm, fov2.res_mm)
    npt.assert_allclose(fov_config.size, fov2.size)


def test_fov_from_oblique_affine_can_be_rebuilt_from_its_repr():
    """The MRD header stores the representation of the FOV configuration."""
    # array axes along +y, +x and -z
    affine = np.array(
        [[0, 3, 0, -96], [3, 0, 0, -80.1], [0, 0, -3, 102.6], [0, 0, 0, 1.0]],
        dtype=np.float32,
    )
    fov_config = FOVConfig.from_affine(affine, np.array([192, 192, 120]))

    rebuilt = eval(repr(fov_config), {"FOVConfig": FOVConfig})

    assert rebuilt.shape == (64, 64, 40)
    npt.assert_allclose(rebuilt.affine, affine, atol=1e-5)
