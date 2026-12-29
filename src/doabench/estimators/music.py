"""MUSIC (MUltiple SIgnal Classification).

The N-M eigenvectors of R̂ with the smallest eigenvalues span the noise subspace Eₙ, which
is orthogonal to every true steering vector. The pseudospectrum

    P(θ) = 1 / ‖Eₙᴴ a(θ)‖²

therefore peaks at the true DOAs. Only the peak *locations* are estimates; the heights
carry no physical meaning.
"""

import numpy as np
from numpy.typing import NDArray

from doabench.arrays import SensorArray
from doabench.estimators.spectrum import SpectrumResult, local_maxima


def music_spectrum(
    covariance: NDArray[np.complex128],
    array: SensorArray,
    n_sources: int,
    grid: NDArray[np.float64],
) -> NDArray[np.float64]:
    """MUSIC pseudospectrum on ``grid`` (linear scale)."""
    _, vecs = np.linalg.eigh(covariance)  # eigenvalues ascending
    noise = vecs[:, : array.n_sensors - n_sources]  # N x (N-M)
    residual = np.sum(np.abs(noise.conj().T @ array.steering(grid)) ** 2, axis=0)
    return 1.0 / residual


def music(
    covariance: NDArray[np.complex128],
    array: SensorArray,
    n_sources: int,
    grid: NDArray[np.float64],
) -> SpectrumResult:
    """MUSIC DOA estimates for a known number of sources."""
    spectrum = music_spectrum(covariance, array, n_sources, grid)
    return SpectrumResult(local_maxima(spectrum, grid, n_sources), spectrum, grid)
