import numpy as np
import pytest

from doabench.arrays import SensorArray
from doabench.estimators import bartlett, bartlett_spectrum, mvdr, mvdr_spectrum
from doabench.grids import uniform_grid

RNG = np.random.default_rng(0)
PLANAR = SensorArray(np.column_stack([RNG.uniform(-1, 1, (6, 2)), np.zeros(6)]))
GRID = uniform_grid(-90, 90, 0.1)
BOTH = pytest.mark.parametrize("estimator", [bartlett, mvdr])


def true_covariance(array, theta, power=1.0, noise_var=0.1):
    a = array.steering(theta)
    return power * a @ a.conj().T + noise_var * np.eye(array.n_sensors)


@pytest.mark.parametrize("array", [SensorArray.ula(4), PLANAR], ids=["ula", "planar"])
@pytest.mark.parametrize("spectrum", [bartlett_spectrum, mvdr_spectrum])
def test_height_at_a_single_source_is_its_power_plus_residual_noise(array, spectrum):
    r = true_covariance(array, 20.0, power=3.0, noise_var=0.2)
    height = spectrum(r, array, np.array([20.0]))[0]
    assert height == pytest.approx(3.0 + 0.2 / array.n_sensors)


@BOTH
def test_single_source_is_unbiased(estimator):
    arr = SensorArray.ula(4)
    result = estimator(true_covariance(arr, 19.7), arr, 1, GRID)
    np.testing.assert_allclose(result.theta, [19.7], atol=1e-9)
    assert result.spectrum.shape == GRID.shape


def test_mvdr_output_power_never_exceeds_bartlett():
    # MVDR minimises output power over all unit-gain weights, and Bartlett uses one of them.
    x = RNG.normal(size=(6, 20)) + 1j * RNG.normal(size=(6, 20))
    r = x @ x.conj().T / 20
    assert np.all(mvdr_spectrum(r, PLANAR, GRID) <= bartlett_spectrum(r, PLANAR, GRID) + 1e-12)


def test_two_source_bias_survives_infinite_snapshots():
    arr = SensorArray.ula(4)
    a = arr.steering([-20.3, 19.7])
    r = a @ np.array([[1, 0.99], [0.99, 1]]) @ a.conj().T + 0.1 * np.eye(4)
    np.testing.assert_allclose(bartlett(r, arr, 2, GRID).theta, [-21.6, 21.0], atol=1e-9)
    np.testing.assert_allclose(mvdr(r, arr, 2, GRID).theta, [-21.3, 20.7], atol=1e-9)


def test_only_mvdr_resolution_improves_with_snr():
    arr, theta = SensorArray.ula(4), [-5.0, 5.0]
    for noise_var, mvdr_resolves in ((0.1, False), (0.01, True)):
        r = true_covariance(arr, theta, noise_var=noise_var)
        est = mvdr(r, arr, 2, GRID).theta
        assert bool(np.all(np.abs(est - theta) <= 5)) is mvdr_resolves
        # Bartlett sees one merged peak, so any second "source" is a distant sidelobe.
        assert not np.all(np.abs(bartlett(r, arr, 2, GRID).theta - theta) <= 5)


def test_mvdr_rejects_a_singular_covariance():
    x = RNG.normal(size=(4, 3)) + 0j  # fewer snapshots than sensors
    with pytest.raises(ValueError, match="singular"):
        mvdr(x @ x.conj().T / 3, SensorArray.ula(4), 2, GRID)
