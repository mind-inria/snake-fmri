r"""B0 off-resonance during the acquisition.

Off-resonance multiplies the signal of each voxel by
:math:`\exp(2i\pi\Delta f(r) (TE + t))`, with :math:`t` the time of a sample relative
to the echo. The term in :math:`TE` is a static phase of the object. The term in
:math:`t` couples space and time, and is approximated by a sum of separable terms,
:math:`\exp(2i\pi\Delta f(r) t) \approx \sum_{l<L} B_l(t) C_l(r)`, so that the
acquisition costs :math:`L` Fourier transforms, applied by
:class:`~mrinufft.operators.off_resonance.MRIFourierCorrected`.
"""

import hashlib
import logging
import threading
from typing import Any, NamedTuple

import numpy as np
from mrinufft.extras import get_orc_factorization
from mrinufft.operators import FourierOperatorBase
from mrinufft.operators.off_resonance import MRIFourierCorrected
from numpy.typing import NDArray

from snake.core.handlers.noise import NOISE_TISSUE
from snake.core.phantom import Phantom, PropTissueEnum

log = logging.getLogger(__name__)

#: Relative error of the exponential above which a warning is emitted.
ERROR_TOLERANCE = 1e-2


class OffResonanceFactors(NamedTuple):
    """Separable approximation of the off-resonance of a field map."""

    time: NDArray[np.complex64]
    """Time interpolators, shape ``(n_samples, rank)``."""
    space: NDArray[np.complex64]
    """Space interpolators including the phase at TE, shape ``(rank, x, y, z)``."""
    error: float
    """Relative error of the exponential, on a subset of the voxels."""

    @property
    def rank(self) -> int:
        """Number of terms of the approximation."""
        return self.time.shape[1]


def _approximation_error(
    time: NDArray,
    space: NDArray,
    delta: NDArray,
    times_s: NDArray,
    mask: NDArray,
    n_voxels: int = 256,
) -> float:
    """Relative error on voxels representative of the frequency distribution."""
    voxels = np.flatnonzero(mask)
    voxels = voxels[np.argsort(delta.imag.ravel()[voxels])]
    quantiles = (np.arange(n_voxels) + 0.5) / n_voxels
    voxels = voxels[np.unique((quantiles * len(voxels)).astype(int))]
    exact = np.exp(np.outer(times_s, delta.ravel()[voxels]))
    approx = time @ space.reshape(len(space), -1)[:, voxels]
    return float(np.linalg.norm(approx - exact) / np.linalg.norm(exact))


def factorize_field_map(
    field_map: NDArray,
    times_ms: NDArray,
    te_ms: float,
    mask: NDArray,
    rank: int = -1,
    method: str = "svd",
    n_bins: int = 4096,
    tolerance: float = 5e-3,
) -> OffResonanceFactors | None:
    """Separate the space and time dependencies of the off-resonance.

    Parameters
    ----------
    field_map : NDArray
        Off-resonance of each voxel, in Hz.
    times_ms : NDArray
        Time of each sample of a shot relative to the echo, in ms.
    te_ms : float
        Echo time, in ms.
    mask : NDArray
        Voxels holding signal. Only they set the range of frequencies to
        approximate.
    rank : int, optional
        Number of terms. ``-1`` starts from the time-bandwidth product and adds
        terms until ``tolerance`` is met or the error stops decreasing.
    method : str, optional
        Factorization of mri-nufft: ``svd``, ``mti`` or ``mfi``.
    n_bins : int, optional
        Number of bins of the field map histogram, which bounds the accuracy.
    tolerance : float, optional
        Relative error of the exponential targeted by the automatic rank.

    Returns
    -------
    OffResonanceFactors or None
        ``None`` if there is no off-resonance where there is signal.
    """
    field_map = np.asarray(field_map, dtype=np.float32)
    mask = np.asarray(mask, dtype=bool)
    if not np.any(field_map[mask]):
        return None
    times_s = np.asarray(times_ms, dtype=np.float32).ravel() * 1e-3
    delta = np.complex64(2j * np.pi) * field_map
    factorize = get_orc_factorization(method)

    def attempt(n_terms: int) -> OffResonanceFactors:
        time, space, _ = factorize(
            field_map=delta,
            readout_time=times_s,
            mask=mask,
            L=n_terms,
            n_bins=n_bins,
        )
        time = np.asarray(time, dtype=np.complex64)
        space = np.asarray(space, dtype=np.complex64)
        error = _approximation_error(time, space, delta, times_s, mask)
        return OffResonanceFactors(time, space, error)

    if rank == -1:
        # Number of phase cycles separating the extreme voxels over the readout,
        # below which no separable approximation is accurate.
        time_bandwidth = np.ptp(field_map[mask]) * np.ptp(times_s)
        best = attempt(int(np.ceil(time_bandwidth)) + 4)
    else:
        best = attempt(rank)
    while rank == -1 and best.error > tolerance:
        trial = attempt(best.rank + max(2, best.rank // 4))
        # stop when more terms no longer help (binning or precision limit)
        if trial.rank <= best.rank or trial.error > 0.8 * best.error:
            break
        best = trial

    frequencies = field_map[mask]
    log.log(
        logging.WARNING if best.error > ERROR_TOLERANCE else logging.INFO,
        "Off-resonance in [%.0f, %.0f] Hz: rank %d, relative error %.2e",
        frequencies.min(),
        frequencies.max(),
        best.rank,
        best.error,
    )
    at_te = np.exp(delta * (te_ms * 1e-3))
    return best._replace(space=(best.space * at_te).astype(np.complex64))


#: Last factorization of each thread, freed with it. The chunks of a worker mostly
#: share their inputs, and factorizing takes seconds.
_worker_memo = threading.local()


def _factorize_reusing_last(
    field_map: NDArray,
    times_ms: NDArray,
    te_ms: float,
    mask: NDArray,
    **settings: Any,
) -> OffResonanceFactors | None:
    """Call :func:`factorize_field_map`, unless the inputs did not change."""
    digest = hashlib.sha1(repr((te_ms, sorted(settings.items()))).encode())
    for array in (field_map, times_ms, mask):
        digest.update(repr((array.shape, array.dtype.str)).encode())
        digest.update(np.ascontiguousarray(array))
    key = digest.digest()
    last_key, factors = getattr(_worker_memo, "last", (None, None))
    if key != last_key:
        factors = factorize_field_map(field_map, times_ms, te_ms, mask, **settings)
        _worker_memo.last = key, factors
    return factors


def _tissue_mask(phantom: Phantom) -> NDArray[np.bool_]:
    """Voxels holding tissue, leaving out the background and the image noise."""
    is_tissue = phantom.props[:, PropTissueEnum.rho] != 0
    is_tissue &= phantom.labels != NOISE_TISSUE
    return np.any(phantom.masks[is_tissue] > 1e-6, axis=0)


class OffResonanceCache:
    """Factorization of the field map, computed again only when the map changes.

    Parameters
    ----------
    times_ms : NDArray
        Time of each sample of a shot relative to the echo, in ms.
    te_ms : float
        Echo time, in ms.
    **settings
        Other parameters of :func:`factorize_field_map`.

    Notes
    -----
    The approximation covers the voxels holding tissue: neither the background
    (``rho=0``) nor the noise of the ``noise-image`` handler.

    Only the field maps are compared between the calls to an instance: changing the
    tissue masks without changing the field map does not trigger a new
    factorization. A new instance reuses the last factorization of its thread if the
    field map, the tissue mask and the parameters are all identical.
    """

    def __init__(self, times_ms: NDArray, te_ms: float, **settings: Any):
        self.times_ms = times_ms
        self.te_ms = te_ms
        self.settings = settings
        self.field_map: NDArray | None = None
        self.factors: OffResonanceFactors | None = None

    def __call__(self, phantom: Phantom) -> OffResonanceFactors | None:
        """Get the factors for the field map of a phantom on the FOV grid."""
        field_map = phantom.field_map
        if field_map is None:
            return None
        if self.field_map is None or not np.array_equal(field_map, self.field_map):
            self.field_map = np.array(field_map)
            self.factors = _factorize_reusing_last(
                field_map,
                self.times_ms,
                self.te_ms,
                mask=_tissue_mask(phantom),
                **self.settings,
            )
        return self.factors


def off_resonance_operator(
    nufft: FourierOperatorBase,
    factors: OffResonanceFactors | None,
    slice_loc: int | None = None,
) -> FourierOperatorBase:
    """Add the off-resonance to a Fourier operator.

    Parameters
    ----------
    nufft : FourierOperatorBase
        Operator, keeping the batch and coil dimensions.
    factors : OffResonanceFactors, optional
        Off-resonance of the volume. ``None`` returns the operator unchanged.
    slice_loc : int, optional
        Index along the last axis for a 2D acquisition.

    Returns
    -------
    FourierOperatorBase
        Operator including the off-resonance.
    """
    if factors is None:
        return nufft
    space = factors.space
    if slice_loc is not None:
        space = space[..., slice_loc]

    return MRIFourierCorrected(nufft, interpolator=(factors.time, space))
