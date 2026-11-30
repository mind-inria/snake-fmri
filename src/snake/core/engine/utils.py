"""Utilities for the MRD format."""

from copy import deepcopy
import scipy as sp
import numpy as np
from numpy.typing import NDArray

from ..phantom import Phantom, DynamicData
from ..simulation import SimConfig


def get_frame_phantom(
    phantom: Phantom,
    dyn_datas: list[DynamicData],
    i: int,
    sim_conf: SimConfig,
) -> tuple[Phantom, NDArray]:
    """Get the phantom at shot ``i``, resampled to the FOV.

    Also returns its affine before resampling (e.g. moved by motion): the resampled
    coil maps only change with it.
    """
    frame_phantom = deepcopy(phantom)
    for dyn_data in dyn_datas:
        frame_phantom = dyn_data.func(frame_phantom, dyn_data.data, i)

    frame_affine = frame_phantom.affine
    frame_phantom = frame_phantom.resample(
        new_affine=sim_conf.fov.affine,
        new_shape=sim_conf.shape,
        use_gpu=True,
    )
    return frame_phantom, frame_affine


def get_phantom_state(
    phantom: Phantom,
    dyn_datas: list[DynamicData],
    i: int,
    sim_conf: SimConfig,
    aggregate: bool = True,
) -> tuple[NDArray, NDArray | None]:
    """Get phantom state after applying all temporal variation.

    Returns the contrast and the coil maps.
    """
    frame_phantom, _ = get_frame_phantom(phantom, dyn_datas, i, sim_conf)
    state = frame_phantom.contrast(
        sim_conf=sim_conf,
        resample=False,
        aggregate=aggregate,
    )
    return state, frame_phantom.smaps


def fft(image: NDArray, axis: tuple[int, ...] | int = -1) -> NDArray:
    """Apply the FFT operator.

    Parameters
    ----------
    image : array
        Image in space.
    axis : int
        Axis to apply the FFT.

    Returns
    -------
    kspace_data : array
        kspace data.
    """
    return sp.fft.ifftshift(
        sp.fft.fftn(sp.fft.fftshift(image, axes=axis), norm="ortho", axes=axis),
        axes=axis,
    )


def get_noise(chunk_data: NDArray, cov: NDArray, rng: np.random.Generator) -> NDArray:
    """Generate noise for a given chunk of k-space data.

    Parameters
    ----------
    chunk_data : NDArray
        K-space data of shape ``(chunk_size, n_coils, ...)``, only its shape is used.
    cov : NDArray
        Hermitian positive semi-definite matrix ``C`` of shape
        ``(n_coils, n_coils)``. The noise ``n`` between coils has
        :math:`E[n n^H] = 2C`: for a real ``C``, the real and imaginary parts are
        independent, each of covariance ``C``.
    rng : np.random.Generator
        Random generator.

    Returns
    -------
    NDArray
        Complex noise with the shape of ``chunk_data``.
    """
    n_coils = cov.shape[0]
    chunk_size, _, *rest = chunk_data.shape
    # square root of the covariance, which may be singular
    values, vectors = np.linalg.eigh(cov)
    root = (vectors * np.sqrt(np.clip(values, 0, None))).astype(np.complex64)
    shape = (n_coils, chunk_size, *rest)
    white = rng.standard_normal(shape, dtype=np.float32) + 1j * rng.standard_normal(
        shape, dtype=np.float32
    )
    noise = np.tensordot(root, white.astype(np.complex64), axes=1)
    return np.moveaxis(noise, 0, 1)
