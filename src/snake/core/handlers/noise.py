"""Handler that add noise to the phantom in the image domain."""

import numpy as np
from numpy.typing import NDArray
from copy import deepcopy

from functools import partial

from ..phantom import Phantom, DynamicData
from ..simulation import SimConfig
from .base import AbstractHandler

#: Label of the tissue holding the noise: it is not anatomy.
NOISE_TISSUE = "noise"


def apply_noise(
    phantom: Phantom, data: NDArray, idx: int, variance: float, seed: int
) -> Phantom:
    """Apply noise to the phantom at time idx."""
    # data holds the index of each shot: idx restarts at 0 in every chunk.
    rng = np.random.default_rng((seed, int(data[0, idx])))
    noise_tissue = rng.standard_normal(size=phantom.masks.shape[1:]) * np.sqrt(variance)
    new_phantom = deepcopy(phantom)
    tissue_idx = list(phantom.labels).index(NOISE_TISSUE)
    new_phantom.masks[tissue_idx] = phantom.masks[tissue_idx] * noise_tissue
    return new_phantom


class NoiseHandler(AbstractHandler):
    """Handler that add noise tot the phantom in the image domain."""

    __handler_name__ = "noise-image"
    variance: float

    def get_static(self, phantom: Phantom, sim_conf: SimConfig) -> Phantom:
        """Add a static noise tissue."""
        noise_tissue = np.ones_like(phantom.masks[0])
        noise_props = np.array([[100000, 100000, 100000, 1, 0]])
        new_phantom = phantom.add_tissue(
            NOISE_TISSUE, noise_tissue, noise_props, phantom.name + "-noise"
        )

        return new_phantom

    def get_dynamic(self, phantom: Phantom, sim_conf: SimConfig) -> DynamicData:
        """Add a dynamic noise tissue."""
        return DynamicData(
            "noise",
            data=np.arange(sim_conf.max_n_shots, dtype=np.int32)[None],
            # the seed would not survive the float32 storage of the data
            func=partial(apply_noise, variance=self.variance, seed=sim_conf.rng_seed),
        )
