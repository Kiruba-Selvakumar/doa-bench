"""Large-sample error covariance of MUSIC.

With h_i = [Dᴴ P⊥ D]_ii, the MUSIC errors are asymptotically Gaussian with covariance

    C_ij = σ²/(2L) · Re[ (Dᴴ P⊥ D)_ij W_ji ] / (h_i h_j),
    W    = Rs⁻¹ + σ² Rs⁻¹ (AᴴA)⁻¹ Rs⁻¹.

Rs⁻¹ is what makes MUSIC fragile: it blows up as the sources become coherent, whereas the
Cramér–Rao bound stays finite. This is a prediction, not a bound. It is a first-order
expansion about the true DOAs, so it describes the width of each pseudospectrum peak and
knows nothing about peaks that merge or vanish. It is therefore optimistic in the threshold
region, where such trials dominate the RMSE.

Reference: P. Stoica and A. Nehorai, "MUSIC, maximum likelihood, and Cramér-Rao bound",
IEEE Trans. ASSP 37(5), 1989.
"""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from doabench.arrays import SensorArray
from doabench.bounds import projected_gram, validate_model


def music_covariance(
    array: SensorArray,
    theta_deg: ArrayLike,
    source_cov: ArrayLike,
    noise_var: float,
    n_snapshots: int,
) -> NDArray[np.float64]:
    """Asymptotic covariance of the MUSIC estimates, shape (M, M), in degrees²."""
    theta, rs = validate_model(array, theta_deg, source_cov, noise_var, n_snapshots)
    if np.linalg.matrix_rank(rs, hermitian=True) < theta.size:
        raise ValueError("source_cov is singular: MUSIC is inconsistent for coherent sources")
    a = array.steering(theta)
    rs_inv = np.linalg.inv(rs)
    w = rs_inv + noise_var * rs_inv @ np.linalg.solve(a.conj().T @ a, rs_inv)
    gram = projected_gram(array, theta)
    h = np.real(np.diag(gram))
    cov = np.real(gram * w.T) / np.outer(h, h)
    return np.rad2deg(np.rad2deg(cov)) * noise_var / (2 * n_snapshots)
