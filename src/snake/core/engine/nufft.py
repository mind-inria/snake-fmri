"""Acquisition engine using nufft."""

from collections.abc import Mapping, Sequence
from typing import Any

import ismrmrd as mrd
import numpy as np
from mrinufft.operators import FourierOperatorBase, get_operator
from numpy.typing import NDArray

from snake.core.phantom import DynamicData, Phantom
from snake.core.phantom.utils import PropTissueEnum
from snake.core.simulation import SimConfig

from .base import BaseAcquisitionEngine
from .off_resonance import OffResonanceCache, off_resonance_operator
from .utils import get_frame_phantom


class NufftAcquisitionEngine(BaseAcquisitionEngine):
    """Acquisition engine using nufft.

    If the phantom has a field map, the off-resonance is simulated during the
    readout (see :mod:`snake.core.engine.off_resonance`). It costs ``orc_rank``
    times more transforms.

    Parameters
    ----------
    orc_rank : int, optional
        Rank of the off-resonance approximation, ``-1`` (default) to meet
        ``orc_tolerance``.
    orc_method : str, optional
        Factorization of mri-nufft: ``svd`` (default), ``mti`` or ``mfi``.
    orc_n_bins : int, optional
        Number of bins of the field map histogram.
    orc_tolerance : float, optional
        Relative error of the off-resonance targeted by the automatic rank.
    """

    __engine_name__ = "NUFFT"
    __mp_mode__ = "spawn"
    supports_off_resonance = True
    model: str = "simple"
    snr: float = np.inf
    slice_2d: bool = False
    orc_rank: int = -1
    orc_method: str = "svd"
    orc_n_bins: int = 4096
    orc_tolerance: float = 5e-3

    def _job_kwargs(self) -> dict[str, Any]:
        orc_settings = {
            "rank": self.orc_rank,
            "method": self.orc_method,
            "n_bins": self.orc_n_bins,
            "tolerance": self.orc_tolerance,
        }
        return super()._job_kwargs() | {"orc_settings": orc_settings}

    def _job_trajectories(
        self,
        dataset: mrd.Dataset,
        hdr: mrd.xsd.ismrmrdHeader,
        sim_conf: SimConfig,
        shot_idx: Sequence[int] | int,
    ) -> NDArray:
        """Get Non Cartesian trajectories from the dataset.

        Returns
        -------
        NDArray
            The trajectories.
        """
        if not isinstance(shot_idx, Sequence):
            shot_idx = [shot_idx]
        head = dataset._dataset["data"][0]["head"]
        n_samples = head["number_of_samples"]
        ndim = head["trajectory_dimensions"]
        trajectories = np.zeros((len(shot_idx), n_samples, ndim), dtype=np.float32)

        for i, s in enumerate(shot_idx):
            trajectories[i] = dataset._dataset["data"][s]["traj"].reshape(
                n_samples, ndim
            )
        return trajectories

    @staticmethod
    def _init_model_nufft(
        samples: NDArray,
        sim_conf: SimConfig,
        backend: str,
        slice_2d: bool = False,
        smaps: NDArray | None = None,
    ) -> FourierOperatorBase:
        """Initialize the nufft operator.

        The coil maps are given at creation: some backends (gpunufft) cannot
        receive coil maps later when created without them.
        """
        kwargs = {}
        if slice_2d and "stacked" in backend:
            raise ValueError("Stacked NUFFT does not support 2D slice")

        if "stacked" in backend:
            kwargs["z_index"] = "auto"

        shape_ = sim_conf.shape
        if slice_2d:
            shape_ = sim_conf.shape[:-1]
        nufft = get_operator(backend)(
            samples,  # will be updated in the loop
            shape=shape_,
            n_coils=sim_conf.hardware.n_coils,
            smaps=smaps,
            density=False,
            squeeze_dims=False,
            **kwargs,
        )
        return nufft

    @staticmethod
    def _update_nufft(
        nufft: FourierOperatorBase | None,
        samples: NDArray,
        smaps: NDArray | None,
        sim_conf: SimConfig,
        backend: str,
        slice_2d: bool = False,
    ) -> FourierOperatorBase:
        """Create the operator at the first shot, else update its samples and maps.

        ``smaps=None`` keeps the current maps: setting them is costly for some
        backends (gpunufft copies them to pinned memory).
        """
        if nufft is None:
            return NufftAcquisitionEngine._init_model_nufft(
                samples, sim_conf, backend=backend, slice_2d=slice_2d, smaps=smaps
            )
        nufft.samples = samples
        if smaps is not None:
            nufft.smaps = smaps
        return nufft

    @staticmethod
    def _sample_times_ms(
        sim_conf: SimConfig,
        trajectories: NDArray,
        sample_times_ms: NDArray | None = None,
    ) -> NDArray:
        """Time of each sample of a shot relative to the echo (ms).

        Either given explicitly (e.g. ramp-sampled EPI, where the samples are not
        equally spaced in time), or from the dwell time, with the echo at the sample
        of the first shot closest to the k-space center.
        """
        n_samples = trajectories.shape[1]
        if sample_times_ms is not None:
            t = np.asarray(sample_times_ms, dtype=np.float32).ravel()
            if t.size != n_samples:
                raise ValueError(
                    f"sample_times_ms has {t.size} values for {n_samples} samples/shot."
                )
            return t
        # double precision: in float32 a constant offset (e.g. kz) hides the minimum
        shot = np.asarray(trajectories[0], dtype=np.float64)
        echo_idx = int(np.argmin(np.sum(shot**2, axis=-1)))
        return sim_conf.hardware.dwell_time_ms * (
            np.arange(n_samples, dtype=np.float32) - echo_idx
        )

    @staticmethod
    def _job_model_T2s(
        phantom: Phantom,
        dyn_datas: list[DynamicData],
        sim_conf: SimConfig,
        trajectories: NDArray,
        nufft_backend: str,
        sample_times_ms: NDArray | None = None,
        **kwargs: Any,
    ) -> np.ndarray:
        """Acquire k-space data with T2s relaxation effect.

        ``sample_times_ms`` optionally gives the time of each sample of a shot
        relative to the echo (default: from the dwell time).
        """
        t_ms = NufftAcquisitionEngine._sample_times_ms(
            sim_conf, trajectories, sample_times_ms
        )
        t2s_decay = np.exp(-t_ms[None, :] / phantom.props[:, PropTissueEnum.T2s, None])
        return NufftAcquisitionEngine._acquire(
            phantom,
            dyn_datas,
            sim_conf,
            trajectories,
            nufft_backend,
            t_ms,
            t2s_decay,
            **kwargs,
        )

    @staticmethod
    def _job_model_simple(
        phantom: Phantom,
        dyn_datas: list[DynamicData],
        sim_conf: SimConfig,
        trajectories: NDArray,
        nufft_backend: str,
        sample_times_ms: NDArray | None = None,
        **kwargs: Any,
    ) -> np.ndarray:
        """Acquire k-space data. No T2s decay."""
        t_ms = NufftAcquisitionEngine._sample_times_ms(
            sim_conf, trajectories, sample_times_ms
        )
        return NufftAcquisitionEngine._acquire(
            phantom,
            dyn_datas,
            sim_conf,
            trajectories,
            nufft_backend,
            t_ms,
            decay=None,
            **kwargs,
        )

    @staticmethod
    def _acquire(
        phantom: Phantom,
        dyn_datas: list[DynamicData],
        sim_conf: SimConfig,
        trajectories: NDArray,
        nufft_backend: str,
        t_ms: NDArray,
        decay: NDArray | None,
        slice_2d: bool = False,
        orc_settings: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> np.ndarray:
        """Acquire the shots of a chunk.

        ``decay``, of shape ``(n_tissues, n_samples)``, weights the signal of each
        tissue along the readout. If ``None``, the tissues are summed in the image
        domain, which costs a single transform per shot.
        """
        chunk_size, n_samples, _ = trajectories.shape
        aggregate = decay is None
        if decay is None:
            decay = np.ones((1, n_samples), dtype=np.float32)

        final_ksp = np.zeros(
            (chunk_size, sim_conf.hardware.n_coils, n_samples), dtype=np.complex64
        )
        nufft = None  # created at the first shot, with its coil maps
        off_resonance = OffResonanceCache(t_ms, sim_conf.seq.TE, **(orc_settings or {}))
        prev_smaps_key = None
        for i, traj in enumerate(trajectories):
            frame, frame_affine = get_frame_phantom(phantom, dyn_datas, i, sim_conf)
            state = frame.contrast(
                sim_conf=sim_conf, resample=False, aggregate=aggregate
            )
            # batch of images (one per tissue, or their sum), with a coil axis
            images = state.reshape(-1, 1, *state.shape[-3:])
            samples, smaps, slice_loc = traj, frame.smaps, None
            if slice_2d:
                slice_loc = round((traj[0, -1] + 0.5) * sim_conf.shape[-1])
                samples = traj[:, :2]
                images = images[..., slice_loc]
                if smaps is not None:
                    # mri-nufft requires contiguous maps
                    smaps = np.ascontiguousarray(smaps[..., slice_loc])
            # The maps only change with the phantom pose or the slice.
            smaps_key = (frame_affine.tobytes(), slice_loc)
            nufft = NufftAcquisitionEngine._update_nufft(
                nufft,
                samples,
                smaps if smaps_key != prev_smaps_key else None,
                sim_conf,
                nufft_backend,
                slice_2d,
            )
            prev_smaps_key = smaps_key
            nufft.n_batchs = len(images)
            operator = off_resonance_operator(nufft, off_resonance(frame), slice_loc)
            # apply the decay and sum over the batch
            final_ksp[i] = np.einsum("kij,kj->ij", operator.op(images), decay)

        return final_ksp

    def _write_chunk_data(
        self, dataset: mrd.Dataset, chunk: Sequence[int], chunk_data: NDArray
    ) -> None:
        shot_idx = np.asarray(chunk)
        acq_chunk = dataset._dataset["data"][shot_idx]
        chunk_data = chunk_data.view(np.float32)
        acq_chunk["data"] = chunk_data.reshape(acq_chunk["data"].shape)
        dataset._dataset["data"][shot_idx] = acq_chunk
