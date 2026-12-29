"""Beamformers: Bartlett (conventional) and MVDR (Capon).

Both scan a power spectrum and need no model of the noise subspace. The number of sources
only decides how many peaks to read off.

    Bartlett:  P(θ) = aᴴ R̂ a / (aᴴa)²
    MVDR:      P(θ) = 1 / (aᴴ R̂⁻¹ a)

Unlike the MUSIC pseudospectrum, the heights are powers: for one source, the output power
of a beam steered to θ with unit gain, noise included.

With more than one source both are *biased*, and more snapshots do not help: each source
shifts the other's peak through the beam pattern. The Cramér–Rao bound for unbiased
estimators therefore does not apply to them. Bartlett cannot separate sources much closer
than a beamwidth at any SNR; MVDR's resolution improves with SNR. In return neither
splits R̂ into subspaces, so neither has the abrupt coherent-source failure of MUSIC.
"""

import numpy as np
from numpy.typing import NDArray

from doabench.arrays import SensorArray
from doabench.estimators.spectrum import SpectrumResult, local_maxima


def bartlett_spectrum(
    covariance: NDArray[np.complex128], array: SensorArray, grid: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Conventional beamformer output power on ``grid`` (linear scale)."""
    a = array.steering(grid)
    return np.sum(a.conj() * (covariance @ a), axis=0).real / array.n_sensors**2


def mvdr_spectrum(
    covariance: NDArray[np.complex128], array: SensorArray, grid: NDArray[np.float64]
) -> NDArray[np.float64]:
    """MVDR output power on ``grid`` (linear scale). Needs an invertible covariance."""
    if np.linalg.matrix_rank(covariance, hermitian=True) < array.n_sensors:
        raise ValueError("covariance is singular: MVDR needs at least N snapshots")
    a = array.steering(grid)
    return 1.0 / np.sum(a.conj() * np.linalg.solve(covariance, a), axis=0).real


def bartlett(
    covariance: NDArray[np.complex128],
    array: SensorArray,
    n_sources: int,
    grid: NDArray[np.float64],
) -> SpectrumResult:
    """DOAs at the ``n_sources`` tallest peaks of the Bartlett spectrum."""
    spectrum = bartlett_spectrum(covariance, array, grid)
    return SpectrumResult(local_maxima(spectrum, grid, n_sources), spectrum, grid)


def mvdr(
    covariance: NDArray[np.complex128],
    array: SensorArray,
    n_sources: int,
    grid: NDArray[np.float64],
) -> SpectrumResult:
    """DOAs at the ``n_sources`` tallest peaks of the MVDR spectrum."""
    spectrum = mvdr_spectrum(covariance, array, grid)
    return SpectrumResult(local_maxima(spectrum, grid, n_sources), spectrum, grid)
