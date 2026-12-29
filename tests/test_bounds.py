import numpy as np
import pytest

from doabench.arrays import SensorArray
from doabench.bounds import crb_deterministic, crb_stochastic, pooled_rmse

RNG = np.random.default_rng(0)
PLANAR = SensorArray(np.column_stack([RNG.uniform(-1, 1, (6, 2)), np.zeros(6)]))
THETA = np.array([-20.3, 19.7])
RS = np.array([[1.0, 0.6 + 0.5j], [0.6 - 0.5j, 2.0]])  # complex, unequal powers
ARRAYS = pytest.mark.parametrize("array", [SensorArray.ula(4), PLANAR], ids=["ula", "planar"])


def jacobian(f, x, h=1e-6):
    """Central differences of a vector function, one column per parameter."""
    steps = h * np.eye(x.size)
    return np.column_stack([(f(x + s) - f(x - s)) / (2 * h) for s in steps])


@ARRAYS
def test_steering_derivative_matches_finite_difference(array):
    for t in (-60.0, 0.0, 33.3):
        numeric = jacobian(lambda x: array.steering(np.rad2deg(x))[:, 0], np.deg2rad([t]))
        np.testing.assert_allclose(array.steering_derivative(t), numeric, atol=1e-7)


@ARRAYS
def test_stochastic_matches_full_fisher_information(array):
    # Slepian-Bangs over every unknown (DOAs, Rs, σ²), with nothing eliminated by hand:
    # F_ij = L tr(R⁻¹ ∂R/∂x_i R⁻¹ ∂R/∂x_j). The DOA block of F⁻¹ is the bound.
    n, sigma2, n_snap = array.n_sensors, 0.3, 50

    def cov(x):
        a = array.steering(np.rad2deg(x[:2]))
        rs = np.array([[x[2], x[4] + 1j * x[5]], [x[4] - 1j * x[5], x[3]]])
        return (a @ rs @ a.conj().T + x[6] * np.eye(n)).ravel()

    x0 = np.array([*np.deg2rad(THETA), 1.0, 2.0, 0.6, 0.5, sigma2])
    r_inv = np.linalg.inv(cov(x0).reshape(n, n))
    dr = [r_inv @ c.reshape(n, n) for c in jacobian(cov, x0).T]
    fisher = n_snap * np.array([[np.trace(p @ q).real for q in dr] for p in dr])
    expected = np.rad2deg(np.rad2deg(np.linalg.inv(fisher)[:2, :2]))
    np.testing.assert_allclose(
        crb_stochastic(array, THETA, RS, sigma2, n_snap), expected, rtol=1e-5
    )


@ARRAYS
def test_deterministic_matches_full_fisher_information(array):
    # Unknowns are the DOAs and every waveform sample; F = (2/σ²) Re(Jᴴ J), J = ∂vec(AS)/∂x.
    sigma2, n_snap = 0.3, 7
    s = RNG.normal(size=(2, n_snap)) + 1j * RNG.normal(size=(2, n_snap))

    def mean(x):
        re, im = x[2:].reshape(2, 2, n_snap)
        return (array.steering(np.rad2deg(x[:2])) @ (re + 1j * im)).ravel()

    j = jacobian(mean, np.concatenate([np.deg2rad(THETA), s.real.ravel(), s.imag.ravel()]))
    fisher = 2 / sigma2 * np.real(j.conj().T @ j)
    expected = np.rad2deg(np.rad2deg(np.linalg.inv(fisher)[:2, :2]))
    actual = crb_deterministic(array, THETA, s @ s.conj().T / n_snap, sigma2, n_snap)
    np.testing.assert_allclose(actual, expected, rtol=1e-5)


@pytest.mark.parametrize("theta", [0.0, 40.0])
def test_single_source_ula_closed_form(theta):
    n, snr, n_snap = 8, 10.0, 100
    k = np.pi * np.cos(np.deg2rad(theta))  # 2π(d/λ)cos θ at d = λ/2
    det = 6 / (n_snap * snr * n * (n**2 - 1) * k**2)
    args = (SensorArray.ula(n), theta, 1.0, 1 / snr, n_snap)
    assert np.deg2rad(pooled_rmse(crb_deterministic(*args))) ** 2 == pytest.approx(det)
    sto = det * (1 + 1 / (n * snr))
    assert np.deg2rad(pooled_rmse(crb_stochastic(*args))) ** 2 == pytest.approx(sto)


def test_stochastic_is_never_below_deterministic():
    args = (SensorArray.ula(4), THETA, RS, 0.3, 50)
    assert np.linalg.eigvalsh(crb_stochastic(*args) - crb_deterministic(*args)).min() > 0


def test_invalid_inputs_are_rejected():
    arr = SensorArray.ula(2)
    with pytest.raises(ValueError, match="M < N"):
        crb_stochastic(arr, THETA, np.eye(2), 0.1, 100)
    with pytest.raises(ValueError, match="shape"):
        crb_stochastic(arr, 0.0, np.eye(2), 0.1, 100)
    with pytest.raises(ValueError, match="Hermitian"):
        crb_stochastic(SensorArray.ula(4), THETA, [[1, 0.5], [0, 1]], 0.1, 100)
    with pytest.raises(ValueError, match="positive"):
        crb_stochastic(arr, 0.0, 1.0, 0.0, 100)
