import numpy as np
import pytest

from doabench.arrays import SensorArray
from doabench.estimators import esprit, root_music

BOTH = pytest.mark.parametrize("estimator", [root_music, esprit])


def true_covariance(array, theta, noise_var=0.1):
    a = array.steering(theta)
    return a @ a.conj().T + noise_var * np.eye(array.n_sensors)


@BOTH
@pytest.mark.parametrize("spacing", [0.5, 0.25, -0.5])
@pytest.mark.parametrize("theta", [[12.34], [-20.3, 19.7], [-50.0, 3.0, 41.7]])
def test_true_covariance_returns_true_doas(estimator, spacing, theta):
    arr = SensorArray.ula(6, spacing)
    np.testing.assert_allclose(
        estimator(true_covariance(arr, theta), arr, len(theta)), theta, atol=1e-4
    )


@BOTH
def test_array_origin_does_not_matter(estimator):
    arr = SensorArray(SensorArray.ula(6).positions + np.array([3.7, 0.0, 0.0]))
    est = estimator(true_covariance(arr, [-20.3, 19.7]), arr, 2)
    np.testing.assert_allclose(est, [-20.3, 19.7], atol=1e-4)


@BOTH
def test_near_noiseless_data(estimator):
    # For Root-MUSIC, near-noiseless data puts double roots on the circle, where
    # round-off decides which side each half falls. Keeping |z| < 1 can report one source twice.
    rng = np.random.default_rng(0)
    arr = SensorArray.ula(6)
    for _ in range(200):
        theta = np.sort(rng.uniform(-60, 60, 2))
        if np.diff(theta) < 5:
            continue
        est = estimator(true_covariance(arr, theta, 1e-9), arr, 2)
        np.testing.assert_allclose(est, theta, atol=1e-3)


@BOTH
def test_endfire_at_half_wavelength(estimator):
    arr = SensorArray.ula(4)
    est = estimator(true_covariance(arr, [90.0]), arr, 1)
    assert abs(est[0]) == pytest.approx(90.0, abs=0.05)  # -90° and +90° are the same


@BOTH
def test_phase_outside_the_visible_region_gives_nan(estimator):
    # Phase step π is no direction at all for d = λ/4, whose steps stop at ±π/2.
    r = true_covariance(SensorArray.ula(4, 0.5), [90.0])
    assert np.all(np.isnan(estimator(r, SensorArray.ula(4, 0.25), 1)))


@BOTH
def test_invalid_inputs_are_rejected(estimator):
    r = np.eye(4, dtype=complex)
    with pytest.raises(ValueError, match="M < N"):
        estimator(r, SensorArray.ula(4), 4)
    with pytest.raises(ValueError, match="ambiguous"):
        estimator(r, SensorArray.ula(4, 0.75), 1)
    with pytest.raises(ValueError, match="uniform linear"):
        estimator(r, SensorArray(np.random.default_rng(0).normal(size=(4, 3))), 1)
