"""Root-MUSIC: MUSIC without a search grid, for uniform linear arrays.

On a ULA the steering vector is a(z) = [1, z, …, z^(N-1)]ᵀ with z = exp(j·2π·d/λ·sin θ), so
the MUSIC null spectrum ‖Eₙᴴ a(z)‖² is a polynomial in z of degree 2(N-1) after multiplying
through by z^(N-1). Its roots come in pairs (z, 1/z*). The M pairs nearest the unit circle
are the sources, and the angle of each root gives the DOA.

The large-sample variance is the same as grid MUSIC's (``asymptotics.music_covariance``).
A root that moves radially off the circle flattens its spectrum peak, and can erase it,
without changing the root's angle, so Root-MUSIC still answers when grid MUSIC finds too few
peaks. It uses the same noise subspace, so it does not repair coherent sources.
"""

import numpy as np
from numpy.typing import NDArray

from doabench.arrays import SensorArray


def root_music(
    covariance: NDArray[np.complex128], array: SensorArray, n_sources: int
) -> NDArray[np.float64]:
    """Root-MUSIC DOA estimates in degrees, shape (M,), ascending.

    Returns all-NaN if one of the M dominant roots lies outside the visible region (possible
    only when d < λ/2): it is not a direction, and the next root in line would be spurious.
    """
    n = array.n_sensors
    if not 0 < n_sources < n:
        raise ValueError(f"need 0 < M < N sources, got M={n_sources}, N={n}")
    spacing = array.ula_spacing()
    if abs(spacing) > 0.5 + 1e-9:
        raise ValueError(f"spacing {spacing:g} exceeds half a wavelength: DOAs are ambiguous")

    _, vecs = np.linalg.eigh(covariance)  # eigenvalues ascending
    noise = vecs[:, : n - n_sources]
    projector = noise @ noise.conj().T
    # aᴴ C a = Σ_k z^k · (sum of the k-th diagonal of C); np.roots wants the highest k first.
    roots = np.roots([np.trace(projector, offset=k) for k in range(n - 1, -n, -1)])
    roots = roots[roots != 0]
    roots = roots[np.argsort(np.abs(np.log(np.abs(roots))), kind="stable")]

    # Drop each root's partner explicitly instead of keeping |z| < 1. At high SNR a pair
    # merges into a double root on the circle, and round-off can put both halves inside.
    omega: list[float] = []
    while roots.size and len(omega) < n_sources:
        z, roots = roots[0], roots[1:]
        if roots.size:
            roots = np.delete(roots, np.argmin(np.abs(roots - 1 / np.conj(z))))
        omega.append(np.angle(z))

    sin_theta = np.array(omega) / (2 * np.pi * spacing)
    # The tolerance keeps sources at endfire when d = λ/2.
    if sin_theta.size < n_sources or np.any(np.abs(sin_theta) > 1 + 1e-9):
        return np.full(n_sources, np.nan)
    return np.sort(np.rad2deg(np.arcsin(np.clip(sin_theta, -1, 1))))
