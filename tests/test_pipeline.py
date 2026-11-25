"""Acquisition and reconstruction of a small non-Cartesian experiment."""

import numpy as np
import pytest

from snake.core.engine import EPIAcquisitionEngine, NufftAcquisitionEngine
from snake.core.handlers.motion.image import RandomMotionImageHandler
from snake.core.phantom import Phantom
from snake.core.sampling import EPI3dAcquisitionSampler, StackOfSpiralSampler
from snake.core.simulation import FOVConfig, GreConfig, HardwareConfig, SimConfig
from snake.mrd_utils import CartesianFrameDataLoader, NonCartesianFrameDataLoader
from snake.toolkit.reconstructors import ConjugateGradientReconstructor

SHAPE = (16, 16, 8)
N_COILS = 4


@pytest.fixture(scope="module")
def sim_conf() -> SimConfig:
    return SimConfig(
        # two volumes of 8 shots
        max_sim_time=0.8,
        seq=GreConfig(TR=50, TE=20, FA=15),
        hardware=HardwareConfig(n_coils=N_COILS, dwell_time_ms=0.004),
        fov=FOVConfig(size=SHAPE, offset=(0, 0, 0), res_mm=(1, 1, 1)),
    )


@pytest.fixture(scope="module")
def phantom() -> Phantom:
    masks = np.zeros((1, *SHAPE), np.float32)
    masks[0, 4:12, 4:12, 2:6] = 1.0
    grid = np.indices(SHAPE).astype(np.float32) / max(SHAPE)
    smaps = np.stack(
        [np.exp(1j * c * grid[c % 2]) * (1 + grid[c % 3]) for c in range(N_COILS)]
    ).astype(np.complex64)
    smaps /= np.linalg.norm(smaps, axis=0)
    return Phantom(
        "box",
        masks,
        np.array(["tissue"]),
        np.array([[1000, 80, 50, 1.0, 0]], np.float32),
        smaps=smaps,
        affine=np.eye(4, dtype=np.float32),
    )


@pytest.mark.parametrize("model", ["simple", "T2s"])
@pytest.mark.parametrize("coil_cov", [None, 2 * np.eye(N_COILS)], ids=["eye", "file"])
def test_acquire_and_reconstruct(tmp_path, sim_conf, phantom, model, coil_cov):
    filename = tmp_path / "data.mrd"
    sampler = StackOfSpiralSampler(
        acsz=1, accelz=1, nb_revolutions=8, obs_time_ms=6, constant=True
    )
    engine = NufftAcquisitionEngine(model=model, snr=1e6)
    engine(
        filename,
        sampler,
        phantom,
        sim_conf,
        coil_cov=coil_cov,
        n_workers=1,
        nufft_backend="finufft",
    )

    reconstructor = ConjugateGradientReconstructor(nufft_backend="finufft", max_iter=15)
    images = reconstructor.reconstruct(NonCartesianFrameDataLoader(filename))

    assert images.shape == (2, *SHAPE)
    truth = phantom.contrast(sim_conf=sim_conf, resample=False)
    image = np.abs(images[0])
    assert np.corrcoef(image.ravel(), truth.ravel())[0, 1] > 0.9


def test_cartesian_acquisition(tmp_path, sim_conf, phantom):
    filename = tmp_path / "epi.mrd"
    sampler = EPI3dAcquisitionSampler(acsz=1, accelz=1)
    engine = EPIAcquisitionEngine(model="simple", snr=0)
    engine(filename, sampler, phantom, sim_conf, n_workers=1)

    loader = CartesianFrameDataLoader(filename)
    with loader:
        frames = list(loader.iter_frames())
        loaded = loader.get_sim_conf()
    _, mask, kspace = frames[0]

    assert loaded.max_sim_time == pytest.approx(sim_conf.max_sim_time)
    assert mask.all()
    truth = phantom.contrast(sim_conf=sim_conf, resample=False) * phantom.smaps
    expected = np.fft.ifftshift(
        np.fft.fftn(
            np.fft.fftshift(truth, axes=(1, 2, 3)), axes=(1, 2, 3), norm="ortho"
        ),
        axes=(1, 2, 3),
    )
    np.testing.assert_allclose(kspace, expected, atol=1e-5 * np.abs(expected).max())


def test_dynamic_data_round_trip(tmp_path, sim_conf, phantom):
    filename = tmp_path / "motion.mrd"
    handler = RandomMotionImageHandler(ts_std_mms=(1, 1, 1), rs_std_degs=(0, 0, 0))
    sampler = StackOfSpiralSampler(
        acsz=1, accelz=1, nb_revolutions=8, obs_time_ms=6, constant=True
    )
    engine = NufftAcquisitionEngine(model="simple", snr=0)
    engine(
        filename,
        sampler,
        phantom,
        sim_conf,
        handlers=[handler],
        n_workers=1,
        nufft_backend="finufft",
    )

    with NonCartesianFrameDataLoader(filename) as loader:
        (motion,) = loader.get_all_dynamic()

    assert handler.__updates_sim_conf__
    assert motion.name == "motion-image"
    assert motion.data.shape == (6, sim_conf.max_n_shots)
    assert not motion.in_kspace
    assert callable(motion.func)
