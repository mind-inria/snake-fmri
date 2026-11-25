"""Test the activation handlers."""

import nibabel as nib
import numpy as np
from numpy.testing import assert_allclose

from snake.core.handlers import AbstractHandler
from snake.core.phantom import Phantom
from snake.core.simulation import SimConfig

SHAPE = (6, 5, 4)


def test_roi_from_file(tmp_path):
    """The ROI of a file is added as is, with the properties of its base tissue."""
    rng = np.random.default_rng(0)
    affine = np.diag([3.0, 3.0, 3.0, 1.0]).astype(np.float32)
    phantom = Phantom(
        "subject",
        rng.random((2, *SHAPE), dtype=np.float32),
        np.array(["wm", "gm"]),
        rng.random((2, 5), dtype=np.float32),
        affine=affine,
    )
    roi = rng.random(SHAPE, dtype=np.float32)
    nib.save(nib.Nifti1Image(roi, affine), tmp_path / "roi.nii.gz")
    handler = AbstractHandler.__registry__["activation-block"](
        block_on=1,
        block_off=1,
        duration=4,
        roi_file=str(tmp_path / "roi.nii.gz"),
    )

    out = handler.get_static(phantom, SimConfig())

    assert list(out.labels) == ["wm", "gm", "ROI"]
    assert_allclose(out.masks[2], roi)
    assert_allclose(out.props[2], phantom.props[1])
