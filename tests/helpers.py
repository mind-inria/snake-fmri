"""Shared test parameters."""

import pytest


def has_gpu() -> bool:
    """Check that cupy is installed and sees a device."""
    try:
        import cupy

        return cupy.cuda.is_available()
    except Exception:  # cupy raises various errors without a driver
        return False


#: Values of a ``use_gpu`` parameter; the GPU case is skipped without a GPU.
USE_GPU = [pytest.param(True, marks=pytest.mark.gpu, id="gpu"), False]
