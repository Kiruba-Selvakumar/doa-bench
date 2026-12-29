"""Cramér–Rao bounds on DOA estimation.

Both bounds are covariance matrices of the DOA vector, in degrees², with the source and
noise parameters treated as unknown nuisances. With D = ∂A/∂θ and P⊥ = I - A(AᴴA)⁻¹Aᴴ:

    deterministic:  σ²/(2L) · { Re[ (Dᴴ P⊥ D) ⊙ Rsᵀ ] }⁻¹
    stochastic:     σ²/(2L) · { Re[ (Dᴴ P⊥ D) ⊙ (Rs Aᴴ R⁻¹ A Rs)ᵀ ] }⁻¹,   R = A Rs Aᴴ + σ²I

They answer different questions. The deterministic (conditional) bound treats the source
waveforms as fixed unknowns, and Rs is then their *sample* covariance S Sᴴ/L. The stochastic
(unconditional) bound treats them as zero-mean circular Gaussian with covariance Rs. The
reference datasets draw Gaussian sources afresh in every trial, so the stochastic bound is
the one to hold their RMSE against. It is never below the deterministic bound evaluated at
the same Rs.

Reference: P. Stoica and A. Nehorai, "Performance study of conditional and unconditional
direction-of-arrival estimation", IEEE Trans. ASSP 38(10), 1990.
"""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from doabench.arrays import SensorArray


def validate_model(
    array: SensorArray,
    theta_deg: ArrayLike,
    source_cov: ArrayLike,
    noise_var: float,
    n_snapshots: int,
) -> tuple[NDArray[np.float64], NDArray[np.complex128]]:
    """Check the arguments shared by every error formula; return (θ, Rs) as arrays."""
    theta = np.atleast_1d(np.asarray(theta_deg, dtype=np.float64))
    rs = np.atleast_2d(np.asarray(source_cov, dtype=np.complex128))
    m = theta.size
    if theta.ndim != 1 or not 0 < m < array.n_sensors:
        raise ValueError(f"need 0 < M < N sources, got M={m}, N={array.n_sensors}")
    if rs.shape != (m, m):
        raise ValueError(f"source_cov must have shape ({m}, {m}), got {rs.shape}")
    if not np.allclose(rs, rs.conj().T):
        raise ValueError("source_cov must be Hermitian")
    if noise_var <= 0 or n_snapshots <= 0:
        raise ValueError("noise_var and n_snapshots must be positive")
    return theta, rs


def projected_gram(array: SensorArray, theta: NDArray[np.float64]) -> NDArray[np.complex128]:
    """Dᴴ P⊥ D, shape (M, M), with derivatives per radian."""
    a = array.steering(theta)
    d = array.steering_derivative(theta)
    d_perp = d - a @ np.linalg.lstsq(a, d, rcond=None)[0]  # P⊥ D
    return d_perp.conj().T @ d_perp  # P⊥ is Hermitian and idempotent


def _bound(
    array: SensorArray,
    theta: NDArray[np.float64],
    weight: NDArray[np.complex128],
    noise_var: float,
    n_snapshots: int,
) -> NDArray[np.float64]:
    """σ²/(2L) · { Re[ (Dᴴ P⊥ D) ⊙ weightᵀ ] }⁻¹, converted from rad² to deg²."""
    h = np.real(projected_gram(array, theta) * weight.T)
    return np.rad2deg(np.rad2deg(np.linalg.inv(h))) * noise_var / (2 * n_snapshots)


def crb_deterministic(
    array: SensorArray,
    theta_deg: ArrayLike,
    source_cov: ArrayLike,
    noise_var: float,
    n_snapshots: int,
) -> NDArray[np.float64]:
    """Deterministic (conditional) CRB, shape (M, M), in degrees²."""
    theta, rs = validate_model(array, theta_deg, source_cov, noise_var, n_snapshots)
    return _bound(array, theta, rs, noise_var, n_snapshots)


def crb_stochastic(
    array: SensorArray,
    theta_deg: ArrayLike,
    source_cov: ArrayLike,
    noise_var: float,
    n_snapshots: int,
) -> NDArray[np.float64]:
    """Stochastic (unconditional) CRB for Gaussian sources, shape (M, M), in degrees²."""
    theta, rs = validate_model(array, theta_deg, source_cov, noise_var, n_snapshots)
    a = array.steering(theta)
    r = a @ rs @ a.conj().T + noise_var * np.eye(array.n_sensors)
    weight = rs @ a.conj().T @ np.linalg.solve(r, a @ rs)
    return _bound(array, theta, weight, noise_var, n_snapshots)


def pooled_rmse(covariance: ArrayLike) -> float:
    """√(tr(C)/M) in degrees: the ``metrics.rmse`` that error covariance C implies.

    For a CRB this is a lower bound on the RMSE of any unbiased estimator; a biased one can
    fall below it.
    """
    return float(np.sqrt(np.mean(np.diag(np.asarray(covariance)))))
