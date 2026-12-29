# doa-bench

Direction-of-arrival (DOA) estimators for sensor arrays, benchmarked against each other and
against the Cramér–Rao bound.

The starting point is a two-estimator study: **MUSIC** (subspace method, cheap) against
**deterministic maximum likelihood** (grid search, O(G^M)) on a 4-element half-wavelength
uniform linear array with two sources. In benign conditions the two are equally accurate.
As the sources become correlated, as a direct path and its multipath reflection are, MUSIC
collapses while ML barely moves:

| source correlation ρ | RMSE MUSIC | RMSE ML | √CRB | MUSIC success | ML success |
|---:|---:|---:|---:|---:|---:|
| 0.00 | 0.197° | 0.198° | 0.199° | 100.0% | 100.0% |
| 0.50 | 0.237° | 0.227° | 0.222° | 100.0% | 100.0% |
| 0.90 | 0.494° | 0.319° | 0.326° | 100.0% | 100.0% |
| 0.95 | 0.885° | 0.363° | 0.359° | 100.0% | 100.0% |
| 0.99 | **6.197°** | **0.389°** | 0.384° | **97.5%** | 100.0% |

200 Monte Carlo trials per row; N = 4, L = 100 snapshots, SNR = 10 dB, true DOAs
[-20.3°, 19.7°]. √CRB is the stochastic (Gaussian-source) bound, pooled over both sources.

ML sits on the bound at every ρ, so its growing error is the problem getting harder, not the
estimator failing. MUSIC's is the estimator: 1.5× the bound at ρ = 0.9 and 16× at ρ = 0.99.
An RMSE slightly below the bound is Monte Carlo scatter (3.5–5% for ML over 200 trials).

Large-sample theory (Stoica & Nehorai, 1989) predicts most of MUSIC's loss:

| source correlation ρ | √CRB | MUSIC, theory | MUSIC, measured |
|---:|---:|---:|---:|
| 0.00 | 0.199° | 0.199° | 0.197° |
| 0.50 | 0.222° | 0.233° | 0.237° |
| 0.90 | 0.326° | 0.517° | 0.494° |
| 0.95 | 0.359° | 0.809° | 0.885° |
| 0.99 | 0.384° | 2.904° | **6.197°** |

At ρ = 0.99 the theory breaks down, because it describes the width of a peak and not peaks
that merge or vanish. Five of the 200 trials fail to resolve the sources. One returns no
estimate, and the other four carry 78% of the squared error; the 195 resolved trials alone
have an RMSE of 2.959°, close to the prediction.

**Root-MUSIC** replaces the grid scan with polynomial rooting. Up to ρ = 0.95 its RMSE is
within 1% of grid MUSIC's. At ρ = 0.99 it answers in every trial, with an RMSE of 3.994° and
99.0% success on the reference data. That is not a cure for coherence: over 5,000 fresh
trials at ρ = 0.99 the success rates are 98.8% and 98.7%, because both methods use the same
noise subspace.

**ESPRIT** needs neither a grid nor root selection, and pays a little accuracy for it:

| source correlation ρ | √CRB | Root-MUSIC | ESPRIT |
|---:|---:|---:|---:|
| 0.00 | 0.199° | 0.197° | 0.204° |
| 0.50 | 0.222° | 0.235° | 0.237° |
| 0.90 | 0.326° | 0.493° | 0.501° |
| 0.95 | 0.359° | 0.878° | 0.921° |
| 0.99 | 0.384° | 3.994° | 4.981° |

The gap is 3% over 5,000 fresh trials at both ρ = 0 and ρ = 0.9. At ρ = 0.99 ESPRIT collapses
as MUSIC does, since it relies on the same split between signal and noise subspaces.

**Bartlett and MVDR** scan a power spectrum without separating signal from noise subspaces:

| source correlation ρ | Bartlett | MVDR | MUSIC | ML |
|---:|---:|---:|---:|---:|
| 0.00 | 0.583° | 0.199° | 0.197° | 0.198° |
| 0.50 | 1.073° | 0.241° | 0.237° | 0.227° |
| 0.90 | 1.299° | 0.490° | 0.494° | 0.319° |
| 0.95 | 1.320° | 0.684° | 0.885° | 0.363° |
| 0.99 | 1.340° | 1.292° | 6.197° | 0.389° |

Both resolve the sources in every trial, and at ρ = 0.99 both beat MUSIC. Their error there is
mostly bias, which more snapshots do not remove: on the exact covariance Bartlett is still
off by 1.3° and MVDR by 1.0°. Being biased, they are not subject to the √CRB above. They also need
wider separation. With uncorrelated sources at 10 dB, centred on broadside, the exact
covariance shows two peaks only from about 25° apart for Bartlett and 13.5° for MVDR; the
sources here are 40° apart.

The mechanism: the source covariance has eigenvalues 1 ± ρ, so as ρ → 1 the signal
subspace collapses toward rank 1, and MUSIC's signal/noise eigenvalue split disappears. In
the data, the sample gap λ₂/λ₃ falls from 17.35× to 1.11× across the sweep. ML never splits
R̂ into subspaces, so it is barely affected.

## Status

**Sprint 2: more estimators, in progress.** Root-MUSIC, ESPRIT, Bartlett and MVDR
are in [`src/doabench/estimators/`](src/doabench/estimators/). Model-order selection is next.

**Sprint 1: bounds and asymptotic theory, done.** The deterministic and stochastic Cramér–Rao bounds are in
[`src/doabench/bounds.py`](src/doabench/bounds.py), tested against a numerical Fisher
information matrix over all unknowns. The analytic MUSIC variance is in
[`src/doabench/asymptotics.py`](src/doabench/asymptotics.py), tested by differentiating the
estimator numerically.

**Sprint 0: foundation, done.** This package is a Python port of an original MATLAB
implementation, and it reproduces that implementation digit for digit: every
estimator result above, plus the eigenvalue tables, single-trial estimates,
search-evaluation counts and pseudospectrum peak heights. The MATLAB outputs are the expected values in
[`tests/test_reproduction.py`](tests/test_reproduction.py), and CI checks them on
Python 3.11–3.13. A first estimate from real multichannel recordings is in
[`spikes/`](spikes/).

## Quickstart

Requires [uv](https://docs.astral.sh/uv/).

```sh
uv sync                                  # create the environment
uv run pytest                            # full suite, including the MATLAB reproduction
uv run pytest tests/test_reproduction.py # just the reproduction
```

```python
from doabench.io import load_reference_mat
from doabench.grids import uniform_grid
from doabench.estimators import music, ml_grid

ds = load_reference_mat("data/reference/doa_dataset_correlated.mat")
r = ds.covariance(trial=0, condition=4)  # rho = 0.99
music(r, ds.array(), 2, uniform_grid(-90, 90, 0.1)).theta  # -> [nan, nan]: no two peaks
ml_grid(r, ds.array(), 2, uniform_grid(-90, 90, 1))  # -> [-19.8, 19.6]
```

## Layout

| path | contents |
|---|---|
| `src/doabench/arrays.py` | sensor geometry from coordinates; steering vectors |
| `src/doabench/estimators/` | MUSIC; Root-MUSIC; ESPRIT; Bartlett; MVDR; deterministic ML (explicit loop and vectorised) |
| `src/doabench/bounds.py` | deterministic and stochastic Cramér–Rao bounds |
| `src/doabench/asymptotics.py` | large-sample error covariance of MUSIC |
| `src/doabench/io.py` | dataset loader, safe against MATLAB's integer compaction |
| `src/doabench/metrics.py` | RMSE, resolution success rate |
| `data/reference/` | the two MATLAB-generated datasets, pinned by `SHA256SUMS` |
| `spikes/` | exploratory scripts: first DOA estimate from the LOCATA recordings |

## Two traps the tests pin down

- **The ML determinant guard.** With d = λ/2, the steering vectors for -90° and +90° are
  identical, so det(AᴴA) = 0 for that pair and round-off turns its cost into an arbitrary
  value that wins the search in many trials (RMSE about 60°). A guard based on angle
  separation misses it, since the two angles are 180° apart; a guard on det(AᴴA) catches it.
- **Grid quantisation.** A 1° ML grid has an RMS floor of 0.29°, above MUSIC's own error.
  Without local refinement, ML measures 0.395° against MUSIC's 0.197° at ρ = 0, which
  inverts the headline result.

## Roadmap

| sprint | theme |
|---|---|
| S0 | foundation: Python port, reproduction tests, CI |
| S1 | Cramér–Rao bound and the analytic MUSIC variance |
| S2 | Bartlett, MVDR, Root-MUSIC, ESPRIT; model-order selection ← *current* |
| S3 | coherent-source repair: forward–backward averaging, spatial smoothing, stochastic ML |
| S4 | wideband processing and simulated reverberation |
| S5 | real multichannel recordings (LOCATA) |
| S6 | operating-envelope maps: SNR × separation × snapshots × coherence |
| S7–S8 | model-based deep learning (deep-unfolded SBL) and a generalisation audit |
