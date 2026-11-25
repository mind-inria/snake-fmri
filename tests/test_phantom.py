"""Test on the phantom object."""

from multiprocessing.managers import SharedMemoryManager

import numpy as np
import pytest
from helpers import USE_GPU
from numpy.testing import assert_allclose, assert_array_equal

from snake.core import Phantom, SimConfig


@pytest.fixture(scope="module")
def sim_config() -> SimConfig:
    return SimConfig(max_sim_time=10)


@pytest.fixture(params=[1, 8], ids=lambda n: f"coils{n}")
def phantom(request) -> Phantom:
    """Small random phantom, with and without coil maps."""
    n_coils = request.param
    rng = np.random.default_rng(0)
    affine = np.eye(4)
    affine[:3, :] = rng.random((3, 4))
    # using prime numbers to catch potential errors with shapes
    shape = (11, 13, 17)
    return Phantom(
        "dummy",
        masks=rng.uniform(0, 1, (5, *shape)),
        labels=np.array(["A", "B", "C", "D", "E"]),
        props=rng.uniform(10, 100, (5, 5)),
        smaps=None if n_coils == 1 else rng.random((n_coils, *shape)),
        affine=affine,
    )


def assert_same_phantom(phantom: Phantom, other: Phantom) -> None:
    assert_allclose(phantom.masks, other.masks)
    assert_array_equal(phantom.labels, other.labels)
    assert_allclose(phantom.props, other.props)
    if phantom.smaps is None:
        assert other.smaps is None
    else:
        assert_allclose(phantom.smaps, other.smaps)
    assert_allclose(phantom.affine, other.affine, rtol=1e-6)


def test_multiprocessing(phantom: Phantom):
    """Check that the shared memory serialization works."""
    with SharedMemoryManager() as smm:
        array_props, _ = phantom.in_shared_memory(smm)
        with Phantom.from_shared_memory(*array_props) as phantom2:
            assert phantom.name == phantom2.name
            assert_same_phantom(phantom, phantom2)


def test_mrd(phantom: Phantom, tmp_path):
    """Test that the phantom is correctly written and read back."""
    dataset = tmp_path / "phantom.mrd"

    phantom.to_mrd_dataset(dataset)
    phantom2 = Phantom.from_mrd_dataset(dataset)
    assert phantom.name == phantom2.name
    assert_same_phantom(phantom, phantom2)


def test_nifti(phantom: Phantom, tmp_path):
    """Test that the phantom is correctly written and read back."""
    base_file, smaps = phantom.to_nifti(tmp_path / "phantom.nii")
    phantom2 = Phantom.from_nifti(
        base_file, smaps=smaps, props=phantom.props, labels=phantom.labels
    )
    assert_same_phantom(phantom, phantom2)


@pytest.mark.parametrize("use_gpu", USE_GPU)
def test_contrast(phantom, sim_config, use_gpu):
    """Test that the phantom can be used in a simulation."""
    contrast = phantom.contrast(sim_conf=sim_config, use_gpu=use_gpu)
    # FIXME: This is not the correct way to test the contrast
    assert np.sum(abs(contrast)) > 0
    assert contrast.shape == sim_config.fov.shape
