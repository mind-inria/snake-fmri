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
        # the single coil case has no field map
        field_map=None
        if n_coils == 1
        else rng.uniform(-100, 100, shape).astype(np.float32),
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
    if phantom.field_map is None:
        assert other.field_map is None
    else:
        assert_allclose(phantom.field_map, other.field_map)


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
    field_map = None
    if phantom.field_map is not None:
        field_map = tmp_path / "phantom_fieldmap.nii"
    phantom2 = Phantom.from_nifti(
        base_file,
        smaps=smaps,
        props=phantom.props,
        labels=phantom.labels,
        field_map=field_map,
    )
    assert_same_phantom(phantom, phantom2)


@pytest.mark.parametrize("filename", ["phantom", "phantom.nii", "phantom.nii.gz"])
def test_nifti_filenames(filename, tmp_path):
    """Each array gets its own file, whatever the extension of the name."""
    shape = (3, 4, 5)
    phantom = Phantom(
        "dummy",
        masks=np.ones((2, *shape), np.float32),
        labels=np.array(["A", "B"]),
        props=np.ones((2, 5), np.float32),
        smaps=np.ones((2, *shape), np.complex64),
        field_map=np.ones(shape, np.float32),
    )

    mask_file, smaps_file = phantom.to_nifti(tmp_path / filename)

    suffix = ".nii.gz" if filename.endswith(".gz") else ".nii"
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        f"phantom{suffix}",
        f"phantom_fieldmap{suffix}",
        f"phantom_smaps{suffix}",
    ]
    assert mask_file == tmp_path / f"phantom{suffix}"
    assert smaps_file == tmp_path / f"phantom_smaps{suffix}"


@pytest.mark.parametrize("use_gpu", USE_GPU)
def test_contrast(phantom, sim_config, use_gpu):
    """Test that the phantom can be used in a simulation."""
    contrast = phantom.contrast(sim_conf=sim_config, use_gpu=use_gpu)
    # FIXME: This is not the correct way to test the contrast
    assert np.sum(abs(contrast)) > 0
    assert contrast.shape == sim_config.fov.shape


@pytest.mark.parametrize("use_gpu", USE_GPU)
def test_field_map_follows_tissues(sim_config, use_gpu):
    """Resampling and adding tissues keep the field map with the object."""
    field_map = np.zeros((8, 8, 8), np.float32)
    field_map[2:6] = 50.0
    phantom = Phantom(
        "dummy",
        masks=np.ones((1, 8, 8, 8), np.float32),
        labels=np.array(["A"]),
        props=np.ones((1, 5), np.float32),
        affine=np.eye(4, dtype=np.float32),
        field_map=field_map,
    )
    shifted = np.eye(4, dtype=np.float32)
    shifted[0, 3] = 1

    moved = phantom.resample(shifted, (8, 8, 8), use_gpu=use_gpu)
    extended = phantom.add_tissue("B", phantom.masks[0], phantom.props)

    assert_allclose(moved.field_map[:-1], field_map[1:], atol=1e-4)
    assert_allclose(extended.field_map, field_map)
    assert_allclose(phantom.copy().field_map, field_map)
