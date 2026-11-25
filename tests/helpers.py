"""Shared test parameters."""

import pytest

#: Values of a ``use_gpu`` parameter; the GPU case is skipped without a GPU.
USE_GPU = [pytest.param(True, marks=pytest.mark.gpu, id="gpu"), False]
