"""NUFFT engine: operators are created with their coil maps."""

import numpy as np
import pytest
from mrinufft import get_operator
from mrinufft.operators import check_backend

from snake.core.engine.nufft import NufftAcquisitionEngine
from snake.core.engine.utils import get_phantom_state
from snake.core.phantom import DynamicData, Phantom
from snake.core.phantom.utils import PropTissueEnum
from snake.core.simulation import FOVConfig, GreConfig, HardwareConfig, SimConfig

SHAPE = (24, 24, 16)
N_COILS = 3


def _setup(n_shots=3, n_samples=200):
    masks = np.zeros((1, *SHAPE), np.float32)
    masks[0, 6:18, 6:18, 4:12] = 1.0
    g = np.indices(SHAPE).astype(np.float32)
    smaps = np.stack(
        [np.exp(1j * 0.2 * c * g[0]) * (1 + 0.02 * c * g[1]) for c in range(N_COILS)]
    ).astype(np.complex64)
    props = np.array([[1500, 80, 30, 1.0, 0]], np.float32)
    phantom = Phantom(
        "test",
        masks,
        np.array(["a"]),
        props,
        smaps=smaps,
        affine=np.eye(4, dtype=np.float32),
    )
    sim_conf = SimConfig(
        seq=GreConfig(TR=50, TE=20, FA=15),
        hardware=HardwareConfig(n_coils=N_COILS, dwell_time_ms=0.05),
        fov=FOVConfig(size=SHAPE, offset=(0, 0, 0), res_mm=(1, 1, 1)),
    )
    sim_conf.seq.TR_eff = sim_conf.seq.TR
    t = np.linspace(-1, 1, n_samples)
    traj = np.stack(
        [
            np.stack(
                [0.4 * t * np.cos(5 * t + s), 0.4 * t * np.sin(5 * t + s), 0.3 * t], -1
            )
            for s in range(n_shots)
        ]
    ).astype(np.float32)
    return phantom, sim_conf, traj


@pytest.mark.parametrize("backend", ["finufft", "gpunufft"])
def test_simple_model_with_coil_maps(backend):
    """Multi-coil acquisition matches a direct NUFFT with the same coil maps."""
    if not check_backend(backend):
        pytest.skip(f"{backend} not available")
    phantom, sim_conf, traj = _setup()
    out = NufftAcquisitionEngine._job_model_simple(phantom, [], sim_conf, traj, backend)
    image = phantom.contrast(sim_conf=sim_conf, resample=False)
    for i, tr in enumerate(traj):
        op = get_operator(backend)(
            tr, shape=SHAPE, n_coils=N_COILS, smaps=phantom.smaps, squeeze_dims=False
        )
        ref = np.asarray(op.op(image.astype(np.complex64)[None])).reshape(N_COILS, -1)
        np.testing.assert_allclose(
            out[i], ref, rtol=1e-3, atol=1e-4 * np.abs(ref).max()
        )


def _shift_affine(phantom, data, i):
    phantom.affine = phantom.affine.copy()
    phantom.affine[:3, 3] += data[:, i]
    return phantom


@pytest.mark.parametrize("backend", ["finufft", "gpunufft"])
@pytest.mark.parametrize("motion", [False, True])
def test_smaps_updated_only_when_pose_changes(backend, motion, monkeypatch):
    """Coil maps are set again only when the phantom moves, and stay correct."""
    if not check_backend(backend):
        pytest.skip(f"{backend} not available")
    phantom, sim_conf, traj = _setup()
    dyn_datas = []
    if motion:
        shifts = np.zeros((3, len(traj)), np.float32)
        shifts[0] = 1.5 * np.arange(len(traj))
        dyn_datas = [DynamicData("shift", shifts, _shift_affine)]

    smaps_set = []
    update = NufftAcquisitionEngine._update_nufft

    def spy(nufft, samples, smaps, *args):
        smaps_set.append(smaps is not None)
        return update(nufft, samples, smaps, *args)

    monkeypatch.setattr(NufftAcquisitionEngine, "_update_nufft", staticmethod(spy))
    out = NufftAcquisitionEngine._job_model_simple(
        phantom, dyn_datas, sim_conf, traj, backend
    )
    assert smaps_set == [True] + [motion] * (len(traj) - 1)

    for i, tr in enumerate(traj):
        image, smaps = get_phantom_state(phantom, dyn_datas, i, sim_conf)
        op = get_operator(backend)(
            tr, shape=SHAPE, n_coils=N_COILS, smaps=smaps, squeeze_dims=False
        )
        ref = np.asarray(op.op(image.astype(np.complex64)[None])).reshape(N_COILS, -1)
        np.testing.assert_allclose(
            out[i], ref, rtol=1e-3, atol=1e-4 * np.abs(ref).max()
        )


@pytest.mark.parametrize("with_smaps", [False, True])
@pytest.mark.parametrize("model", ["simple", "T2s"])
def test_slice_2d_acquires_the_slice_of_the_shot(model, with_smaps):
    """The slice index is recovered despite the float32 rounding of kz."""
    phantom, sim_conf, traj = _setup(n_shots=1)
    n_slices = 44
    shape = (*SHAPE[:2], n_slices)
    sim_conf.fov = FOVConfig(size=shape, offset=(0, 0, 0), res_mm=(1, 1, 1))
    rng = np.random.default_rng(0)
    phantom.masks = rng.random((1, *shape)).astype(np.float32)
    if with_smaps:
        phantom.smaps = rng.random((N_COILS, *shape)).astype(np.complex64)
    else:
        phantom.smaps = None
        sim_conf.hardware.n_coils = 1
    n_coils = sim_conf.hardware.n_coils
    phantom.props[:, PropTissueEnum.T2s] = np.inf
    traj = np.repeat(traj, n_slices, axis=0)
    kz = (np.arange(n_slices) - n_slices // 2) / n_slices
    traj[..., 2] = kz.astype(np.float32)[:, None]
    job = getattr(NufftAcquisitionEngine, f"_job_model_{model}")

    out = job(phantom, [], sim_conf, traj, "finufft", slice_2d=True)

    image = phantom.contrast(sim_conf=sim_conf, resample=False).astype(np.complex64)
    coil_images = image[None] * (phantom.smaps if with_smaps else 1)
    for i, shot in enumerate(traj):
        op = get_operator("finufft")(
            shot[:, :2], shape=shape[:2], n_coils=n_coils, squeeze_dims=False
        )
        ref = op.op(np.ascontiguousarray(coil_images[None, ..., i]))[0]
        np.testing.assert_allclose(
            out[i], ref, rtol=1e-3, atol=1e-4 * np.abs(ref).max()
        )
