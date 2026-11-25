"""utilities for phantoms."""

from numpy.typing import NDArray
from enum import IntEnum
from snake._meta import NoCaseEnum
from importlib.resources import files
from scipy.ndimage import zoom


def resize_tissues(
    input: NDArray, output: NDArray, i: int, z: tuple[float], order: int = 3
) -> None:
    """Resize the tissues."""
    output[i] = zoom(input[i], z, order=order)


class PropTissueEnum(IntEnum):
    """Enum for the tissue properties."""

    T1 = 0
    T2 = 1
    T2s = 2
    rho = 3
    chi = 4


class TissueFile(str, NoCaseEnum):
    """Enum for the tissue properties file."""

    tissue_1T5 = str(files("snake.core.phantom.data") / "tissues_properties_1T5.csv")
    # Brain tissues only (T1, T2, T2* in ms; rho is the water content; chi in ppm).
    # NOT yet checked against the papers' full text:
    # - T1, T2 of WM and GM: Wansapura et al., JMRI 9:531 (1999). T2 taken as GM
    #   110, WM 80; an abstract summary lists the two the other way round.
    # - T2* of GM: Peters et al., Magnetic Resonance Imaging 25:748 (2007), as
    #   cited by others. T2* of WM (53.2): same paper, unconfirmed.
    # - Water content: Abbas et al. (2019), PMC6934004.
    # - CSF: weakest values. T1 3817 (reported range), T2 2000 (PMC6786861), T2*
    #   234.5 (ventricles, field strength not confirmed).
    # chi: same value as the other tables.
    tissue_3T = str(files("snake.core.phantom.data") / "tissues_properties_3T.csv")
    tissue_7T = str(files("snake.core.phantom.data") / "tissues_properties_7T.csv")
