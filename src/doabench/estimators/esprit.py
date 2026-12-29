"""ESPRIT (Estimation of Signal Parameters via Rotational Invariance Techniques).

Sensors 1…N-1 and 2…N of a ULA are the same subarray shifted by d, so their steering
matrices differ only by a phase per source: A₂ = A₁ Φ, Φ = diag(exp(j·2π·d/λ·sin θ_i)). The
signal eigenvectors Eₛ span the same space as A, hence E₂ = E₁ Ψ with Ψ similar to Φ, and
the eigenvalue phases of Ψ are the DOAs. There is no search and no root selection.

Ψ is solved by ordinary least squares with maximally overlapping subarrays. Total least
squares has the same large-sample variance and was no more accurate on the reference
scenario, so it is not provided.
"""

import numpy as np
from numpy.typing import NDArray

from doabench.arrays import SensorArray
from doabench.estimators._ula import phases_to_doas, unambiguous_spacing


def esprit(
    covariance: NDArray[np.complex128], array: SensorArray, n_sources: int
) -> NDArray[np.float64]:
    """Least-squares ESPRIT DOA estimates in degrees, shape (M,), ascending.

    Returns all-NaN if an eigenvalue phase lies outside the visible region (possible only
    when d < λ/2).
    """
    spacing = unambiguous_spacing(array, n_sources)
    _, vecs = np.linalg.eigh(covariance)  # eigenvalues ascending
    signal = vecs[:, array.n_sensors - n_sources :]
    psi = np.linalg.lstsq(signal[:-1], signal[1:], rcond=None)[0]
    return phases_to_doas(np.angle(np.linalg.eigvals(psi)), spacing)
