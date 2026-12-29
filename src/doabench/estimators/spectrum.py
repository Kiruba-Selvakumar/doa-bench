"""Peak picking shared by the grid-scanning estimators (MUSIC, Bartlett, MVDR)."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class SpectrumResult:
    theta: NDArray[np.float64]  # (M,) ascending, or all-NaN if fewer than M peaks
    spectrum: NDArray[np.float64]  # (G,) linear scale
    grid: NDArray[np.float64]  # (G,) degrees


def local_maxima(
    values: NDArray[np.float64], grid: NDArray[np.float64], count: int
) -> NDArray[np.float64]:
    """Locations of the ``count`` tallest interior local maxima, ascending.

    The ``count`` largest *values* are the wrong answer: they sit on the flank of the same
    tall peak and would report one source twice. Returns all-NaN when fewer than ``count``
    maxima exist, e.g. when two peaks merge or a weak source sinks into the noise floor, so
    the caller can count a resolution failure instead of reporting a wrong angle.
    """
    v = np.asarray(values)
    interior = (v[1:-1] > v[:-2]) & (v[1:-1] >= v[2:])
    peaks = np.flatnonzero(interior) + 1
    if peaks.size < count:
        return np.full(count, np.nan)
    tallest = peaks[np.argsort(-v[peaks], kind="stable")[:count]]
    return np.sort(grid[tallest])
