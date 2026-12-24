"""Posterior diagnostics for simulation-based inference.

A trained posterior that has never been checked is an unvalidated claim. This
module collects the standard checks and reports them as plain dictionaries that
can be tabulated directly:

* **Simulation-based calibration** (Talts et al., 2018): if the posterior is
  correctly calibrated, the rank of each ground-truth parameter within its
  posterior sample is uniformly distributed. Non-uniform ranks localise the
  failure - a U-shape means over-confidence, a hump means under-confidence.
* **Expected coverage / TARP** (Lemos et al., 2023): the fraction of test cases
  whose true parameter falls inside a credible region of nominal level alpha
  should equal alpha.
* **Normalised point-estimate error**: posterior-mean error in prior-range
  units. A posterior carrying no information scores 0.25, since it reproduces
  the prior and reports its mean.
* **Posterior shrinkage and z-score** (Betancourt, 2018): shrinkage measures how
  much the posterior narrows relative to the prior; the z-score measures whether
  the truth sits where the posterior says it should. Together they separate
  "informative and accurate" from "confident and wrong".
* **Posterior predictive checks**: re-simulate from posterior samples and
  compare summary statistics with the observation.
"""

from __future__ import annotations

import numpy as np
import torch

__all__ = [
    "evaluate_posterior",
    "expected_coverage",
    "point_estimate_error",
    "posterior_predictive_check",
    "shrinkage_and_zscore",
    "simulation_based_calibration",
]


def evaluate_posterior(
    posterior,
    theta_test: torch.Tensor,
    x_test: torch.Tensor,
    prior_bounds: dict[str, tuple[float, float]],
    param_names: tuple[str, ...],
    n_posterior_samples: int = 1000,
    credible_levels: tuple[float, ...] = (0.5, 0.68, 0.9, 0.95),
) -> dict:
    """Compute every per-test-case diagnostic from one pass of sampling.

    :func:`point_estimate_error`, :func:`shrinkage_and_zscore` and
    :func:`expected_coverage` each draw their own posterior samples, which
    triples the cost when all three are wanted. This function draws once per
    test case and derives all of them, which is the recommended entry point for
    a benchmark sweep. The individual functions remain available for ad-hoc use.

    Returns
    -------
    dict
        Keys ``normalised_error``, ``shrinkage``, ``zscore`` and ``coverage``,
        each holding the same fields as the dedicated function would return.
    """
    widths = np.array([prior_bounds[n][1] - prior_bounds[n][0] for n in param_names])
    prior_std = widths / np.sqrt(12.0)
    n_test, n_params = theta_test.shape

    errors = np.zeros((n_test, n_params))
    shrink = np.zeros((n_test, n_params))
    zscore = np.zeros((n_test, n_params))
    inside = np.zeros((len(credible_levels), n_test, n_params), dtype=bool)

    for i in range(n_test):
        samples = posterior.sample(
            (n_posterior_samples,), x=x_test[i], show_progress_bars=False
        ).numpy()
        truth = theta_test[i].numpy()
        mu, sd = samples.mean(axis=0), samples.std(axis=0)

        errors[i] = np.abs(mu - truth) / widths
        shrink[i] = 1.0 - (sd / prior_std) ** 2
        zscore[i] = (mu - truth) / np.maximum(sd, 1e-12)
        for li, level in enumerate(credible_levels):
            lo = np.quantile(samples, (1 - level) / 2, axis=0)
            hi = np.quantile(samples, 1 - (1 - level) / 2, axis=0)
            inside[li, i] = (truth >= lo) & (truth <= hi)

    coverage = inside.mean(axis=1)
    return {
        "n_test": n_test,
        "normalised_error": {
            "normalised_abs_error": errors,
            "median_per_parameter": np.median(errors, axis=0).tolist(),
            "median_overall": float(np.median(errors)),
            "uninformative_baseline": 0.25,
        },
        "shrinkage": {
            "shrinkage": shrink,
            "shrinkage_median": np.median(shrink, axis=0).tolist(),
        },
        "zscore": {
            "zscore": zscore,
            "zscore_abs_median": np.median(np.abs(zscore), axis=0).tolist(),
        },
        "coverage": {
            "credible_levels": list(credible_levels),
            "coverage_per_parameter": coverage.tolist(),
            "coverage_pooled": coverage.mean(axis=1).tolist(),
            "standard_error": np.sqrt(coverage * (1 - coverage) / n_test).tolist(),
        },
    }


def simulation_based_calibration(
    posterior,
    theta_test: torch.Tensor,
    x_test: torch.Tensor,
    n_posterior_samples: int = 1000,
    n_bins: int = 20,
) -> dict:
    """Run simulation-based calibration and test rank uniformity.

    Returns
    -------
    dict
        ``ranks`` (n_test, n_params), per-parameter Kolmogorov-Smirnov and
        chi-square p-values against the uniform distribution, and the
        ``c2st``-free summary statistics needed for a calibration table.
    """
    from sbi.diagnostics import check_sbc, run_sbc

    ranks, dap_samples = run_sbc(
        theta_test,
        x_test,
        posterior,
        num_posterior_samples=n_posterior_samples,
        show_progress_bar=False,
    )
    stats = check_sbc(
        ranks, theta_test, dap_samples, num_posterior_samples=n_posterior_samples
    )
    ranks_np = ranks.numpy()
    n_test = ranks_np.shape[0]

    # Chi-square test of uniformity on binned ranks, per parameter.
    chi2_p: list[float] = []
    from scipy import stats as sps

    for j in range(ranks_np.shape[1]):
        counts, _ = np.histogram(
            ranks_np[:, j], bins=n_bins, range=(0, n_posterior_samples)
        )
        expected = n_test / n_bins
        chi2 = float(np.sum((counts - expected) ** 2 / expected))
        chi2_p.append(float(sps.chi2.sf(chi2, df=n_bins - 1)))

    return {
        "ranks": ranks_np,
        "n_test": n_test,
        "n_posterior_samples": n_posterior_samples,
        "ks_pvals": {k: v.numpy().tolist() for k, v in stats.items() if "ks" in k.lower()},
        "chi2_pvals": chi2_p,
        "raw_check_sbc": {k: v.numpy().tolist() for k, v in stats.items()},
    }


def expected_coverage(
    posterior,
    theta_test: torch.Tensor,
    x_test: torch.Tensor,
    n_posterior_samples: int = 1000,
    credible_levels: tuple[float, ...] = (0.5, 0.68, 0.9, 0.95),
) -> dict:
    """Empirical coverage of central credible intervals, per parameter.

    For each test case the per-parameter central interval of the requested level
    is formed from posterior samples, and the fraction of cases containing the
    truth is reported. Well-calibrated inference puts the empirical fraction at
    the nominal level, within binomial error.
    """
    n_test, n_params = theta_test.shape
    inside = np.zeros((len(credible_levels), n_test, n_params), dtype=bool)

    for i in range(n_test):
        samples = (
            posterior.sample(
                (n_posterior_samples,), x=x_test[i], show_progress_bars=False
            )
            .numpy()
        )
        truth = theta_test[i].numpy()
        for li, level in enumerate(credible_levels):
            lo = np.quantile(samples, (1 - level) / 2, axis=0)
            hi = np.quantile(samples, 1 - (1 - level) / 2, axis=0)
            inside[li, i] = (truth >= lo) & (truth <= hi)

    coverage = inside.mean(axis=1)  # (levels, params)
    se = np.sqrt(coverage * (1 - coverage) / n_test)
    return {
        "credible_levels": list(credible_levels),
        "coverage_per_parameter": coverage.tolist(),
        "coverage_pooled": coverage.mean(axis=1).tolist(),
        "standard_error": se.tolist(),
        "n_test": n_test,
    }


def shrinkage_and_zscore(
    posterior,
    theta_test: torch.Tensor,
    x_test: torch.Tensor,
    prior_std: np.ndarray,
    n_posterior_samples: int = 1000,
) -> dict:
    """Posterior shrinkage and z-score for every test case and parameter.

    ``shrinkage = 1 - (posterior_sd / prior_sd)^2`` approaches 1 when the data
    are informative and 0 when the posterior merely reproduces the prior.
    ``z = (posterior_mean - truth) / posterior_sd`` should be of order 1.
    """
    n_test, n_params = theta_test.shape
    shrink = np.zeros((n_test, n_params))
    zscore = np.zeros((n_test, n_params))

    for i in range(n_test):
        s = posterior.sample(
            (n_posterior_samples,), x=x_test[i], show_progress_bars=False
        ).numpy()
        mu, sd = s.mean(axis=0), s.std(axis=0)
        truth = theta_test[i].numpy()
        shrink[i] = 1.0 - (sd / prior_std) ** 2
        zscore[i] = (mu - truth) / np.maximum(sd, 1e-12)

    return {
        "shrinkage": shrink,
        "zscore": zscore,
        "shrinkage_median": np.median(shrink, axis=0).tolist(),
        "zscore_abs_median": np.median(np.abs(zscore), axis=0).tolist(),
    }


def point_estimate_error(
    posterior,
    theta_test: torch.Tensor,
    x_test: torch.Tensor,
    prior_bounds: dict[str, tuple[float, float]],
    param_names: tuple[str, ...],
    n_posterior_samples: int = 1000,
) -> dict:
    """Normalised error of the posterior-mean point estimate.

    Errors are divided by the prior range so parameters on very different scales
    (a conductance in mS/cm^2 and a time constant in ms) are comparable.

    The reference value is **0.25**, not 1/3. For a uniform prior on [0, 1], a
    posterior carrying no information reproduces the prior, so its mean is 0.5
    and the expected (and median) absolute error is 1/4. The familiar 1/3 is the
    mean distance between two *independent* uniform draws, which is the error of
    an estimator that samples the prior rather than reporting its mean - a
    different and worse estimator. Using 1/3 here would flatter any posterior.
    """
    widths = np.array([prior_bounds[n][1] - prior_bounds[n][0] for n in param_names])
    n_test = theta_test.shape[0]
    errors = np.zeros((n_test, len(param_names)))

    for i in range(n_test):
        s = posterior.sample(
            (n_posterior_samples,), x=x_test[i], show_progress_bars=False
        ).numpy()
        errors[i] = np.abs(s.mean(axis=0) - theta_test[i].numpy()) / widths

    return {
        "normalised_abs_error": errors,
        "median_per_parameter": np.median(errors, axis=0).tolist(),
        "median_overall": float(np.median(errors)),
        "uninformative_baseline": 0.25,
    }


def posterior_predictive_check(
    posterior,
    x_observed: torch.Tensor,
    simulator,
    summarise,
    n_samples: int = 100,
) -> dict:
    """Re-simulate from the posterior and compare summaries with the observation.

    Returns the posterior-predictive summary matrix together with the
    standardised discrepancy per feature, so a feature the model cannot
    reproduce is visible rather than averaged away.
    """
    theta_pp = posterior.sample((n_samples,), x=x_observed, show_progress_bars=False)
    x_pp = summarise(simulator(theta_pp.numpy()))
    obs = x_observed.numpy().ravel()
    mu, sd = x_pp.mean(axis=0), x_pp.std(axis=0)
    return {
        "x_predictive": x_pp,
        "observed": obs,
        "predictive_mean": mu.tolist(),
        "predictive_std": sd.tolist(),
        "standardised_discrepancy": ((obs - mu) / np.maximum(sd, 1e-12)).tolist(),
    }
