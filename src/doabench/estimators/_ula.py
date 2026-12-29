"""Steps shared by the grid-free estimators, which need a uniform linear array."""

import numpy as np
from numpy.typing import NDArray

from doabench.arrays import SensorArray


def unambiguous_spacing(array: SensorArray, n_sources: int) -> float:
    """Element spacing in wavelengths, after checking that M < N and |d| ≤ λ/2."""
    if not 0 < n_sources < array.n_sensors:
        raise ValueError(f"need 0 < M < N sources, got M={n_sources}, N={array.n_sensors}")
    spacing = array.ula_spacing()
    if abs(spacing) > 0.5 + 1e-9:
        raise ValueError(f"spacing {spacing:g} exceeds half a wavelength: DOAs are ambiguous")
    return spacing


def phases_to_doas(phases: NDArray[np.float64], spacing: float) -> NDArray[np.float64]:
    """Convert sensor-to-sensor phase steps 2π·d/λ·sin θ to ascending DOAs in degrees.

    All-NaN if any phase lies outside the visible region (possible only when d < λ/2),
    since it is then no direction at all.
    """
    sin_theta = np.asarray(phases) / (2 * np.pi * spacing)
    if np.any(np.abs(sin_theta) > 1 + 1e-9):  # the tolerance keeps endfire at d = λ/2
        return np.full(sin_theta.size, np.nan)
    return np.sort(np.rad2deg(np.arcsin(np.clip(sin_theta, -1, 1))))
