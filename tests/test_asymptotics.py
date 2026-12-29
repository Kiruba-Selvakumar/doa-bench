import numpy as np
import pytest

from doabench.arrays import SensorArray
from doabench.asymptotics import music_covariance
from doabench.bounds import crb_stochastic

RNG = np.random.default_rng(0)
PLANAR = SensorArray(np.column_stack([RNG.uniform(-1, 1, (6, 2)), np.zeros(6)]))
THETA = np.array([-20.3, 19.7])
RS = np.array([[1.0, 0.6 + 0.5j], [0.6 - 0.5j, 2.0]])  # complex, unequal powers
ARRAYS = pytest.mark.parametrize("array", [SensorArray.ula(4), PLANAR], ids=["ula", "planar"])


def null_spectrum_root(r, array, theta0):
    """Zeros (radians) of d/dθ ‖Eₙᴴa(θ)‖² nearest theta0, by Newton iteration."""
    noise = np.linalg.eigh(r)[1][:, : array.n_sensors - theta0.size]

    def slope(t):
        a = array.steering(np.rad2deg(t))
        d = array.steering_derivative(np.rad2deg(t))
        return 2 * np.real(np.sum((noise.conj().T @ d).conj() * (noise.conj().T @ a), axis=0))

    t, h = theta0, 1e-5
    for _ in range(8):
        t = t - slope(t) * 2 * h / (slope(t + h) - slope(t - h))
    return t


@ARRAYS
def test_matches_delta_method(array):
    # Independent route: differentiate the estimator itself with respect to R̂, then
    # propagate the sampling covariance of R̂. Writing dθ_i = tr(B_i dR), Gaussian snapshots
    # give cov(θ_i, θ_j) = tr(B_i R B_j R) / L.
    n, sigma2, n_snap, h = array.n_sensors, 0.3, 50, 1e-5
    a, theta = array.steering(THETA), np.deg2rad(THETA)
    r = a @ RS @ a.conj().T + sigma2 * np.eye(n)

    b = np.zeros((2, n, n), dtype=complex)
    for p in range(n):
        for q in range(p, n):
            for unit in (1.0,) if p == q else (1.0, 1j):
                e = np.zeros((n, n), dtype=complex)
                e[p, q], e[q, p] = unit, np.conj(unit)
                up = null_spectrum_root(r + h * e, array, theta)
                down = null_spectrum_root(r - h * e, array, theta)
                # e is an orthogonal basis of Hermitian matrices under tr(XY)
                b += ((up - down) / (2 * h) / np.sum(np.abs(e) ** 2))[:, None, None] * e

    expected = [[np.trace(x @ r @ y @ r).real / n_snap for y in b] for x in b]
    np.testing.assert_allclose(
        music_covariance(array, THETA, RS, sigma2, n_snap),
        np.rad2deg(np.rad2deg(expected)),
        rtol=1e-6,
    )


def test_single_source_music_is_efficient():
    args = (SensorArray.ula(8), 25.0, 1.0, 0.1, 100)
    np.testing.assert_allclose(music_covariance(*args), crb_stochastic(*args))


def test_never_below_the_crb():
    args = (SensorArray.ula(4), THETA, RS, 0.3, 50)
    assert np.linalg.eigvalsh(music_covariance(*args) - crb_stochastic(*args)).min() > 0


def test_coherent_sources_are_rejected_but_the_crb_stays_finite():
    args = (SensorArray.ula(4), THETA, np.ones((2, 2)), 0.1, 100)
    with pytest.raises(ValueError, match="singular"):
        music_covariance(*args)
    assert np.all(np.isfinite(crb_stochastic(*args)))
