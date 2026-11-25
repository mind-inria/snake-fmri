"""Configuration for pytest.

Tests needing a GPU carry the ``gpu`` marker and are skipped when none is usable.
Select them with ``-m gpu``, or drop them with ``-m "not gpu"``.
"""

import pytest


def has_gpu() -> bool:
    """Check that cupy is installed and sees a device."""
    try:
        import cupy

        return cupy.cuda.is_available()
    except Exception:  # cupy raises various errors without a driver
        return False


def pytest_collection_modifyitems(config, items):
    """Skip the GPU tests on machines without one."""
    if has_gpu():
        return
    skip = pytest.mark.skip(reason="No GPU available.")
    for item in items:
        if item.get_closest_marker("gpu"):
            item.add_marker(skip)
