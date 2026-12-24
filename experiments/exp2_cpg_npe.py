"""Experiment 2: posterior inference for a half-centre CPG, and its degeneracy.

A rhythm-generating circuit is the harder test case: many conductance
combinations produce near-identical rhythms, so a trustworthy posterior should
be wide along the degenerate directions and narrow along the identifiable ones.
This experiment quantifies that rather than asserting it.

Reported:
  * prior-predictive regime composition (how much of conductance space is rhythmic)
  * per-parameter shrinkage - which conductances the rhythm actually constrains
  * posterior correlation structure - compensatory parameter pairs
  * posterior-predictive rhythm features against the reference rhythm
  * calibration (coverage, SBC) on held-out rhythms

Run:  python experiments/exp2_cpg_npe.py
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import numpy as np
import torch

warnings.filterwarnings("ignore")

from neuroinfer.features import CPG_FEATURE_NAMES, cpg_summary_stats
from neuroinfer.inference import (
    build_box_prior,
    evaluate_posterior,
    posterior_predictive_check,
    simulate_for_sbi,
    simulation_based_calibration,
    train_npe,
)
from neuroinfer.models.cpg import PARAM_NAMES, PRIOR_BOUNDS, CPGConfig, CPGSimulator

BUDGET = 10_000
N_TEST = 100
N_POSTERIOR = 1_000
SEED = 20261213
RESULTS = Path(__file__).resolve().parents[1] / "results"

#: Reference rhythm: ~520 ms period, ~43% duty cycle, antiphase (phase lag 0.5).
THETA_REFERENCE = np.array([[60.0, 10.0, 0.1, 0.6, 0.2, 2.0, 50.0]])


def classify_regimes(features: np.ndarray) -> dict:
    """Classify summary vectors into rhythm regimes.

    A draw counts as an alternating burster when it has a measurable burst
    period, at least three spikes per burst, and an alternation index above 0.3.
    """
    period, spikes_per_burst, alternation = features[:, 0], features[:, 3], features[:, 7]
    bursting = (period > 0) & (spikes_per_burst >= 3) & (alternation > 0.3)
    any_rhythm = period > 0
    return {
        "n": int(features.shape[0]),
        "alternating_bursting_fraction": float(bursting.mean()),
        "any_rhythm_fraction": float(any_rhythm.mean()),
        "silent_or_nonrhythmic_fraction": float((~any_rhythm).mean()),
        "median_period_ms_bursting": float(np.median(period[bursting])) if bursting.any() else None,
        "median_spikes_per_burst_bursting": (
            float(np.median(spikes_per_burst[bursting])) if bursting.any() else None
        ),
        "median_duty_cycle_bursting": (
            float(np.median(features[bursting, 2])) if bursting.any() else None
        ),
    }


def main() -> dict:
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    config = CPGConfig()
    simulator = CPGSimulator(config=config, seed=SEED)
    dt_stored = config.dt_stored

    def summarise(traces: np.ndarray) -> np.ndarray:
        return cpg_summary_stats(traces, dt=dt_stored)

    prior = build_box_prior(PRIOR_BOUNDS, PARAM_NAMES)

    print(f"Simulating training set ({BUDGET}) ...", flush=True)
    theta, x, sim_budget = simulate_for_sbi(
        prior.sample((BUDGET,)), simulator.run, summarise, chunk_size=250, verbose=True
    )
    print(f"  {sim_budget.n_valid}/{BUDGET} valid at "
          f"{sim_budget.simulations_per_second:.1f} sims/s", flush=True)

    regimes = classify_regimes(x.numpy())
    print(f"  prior-predictive bursting fraction: "
          f"{regimes['alternating_bursting_fraction']:.1%}", flush=True)

    print("Simulating held-out test set ...", flush=True)
    theta_test, x_test, _ = simulate_for_sbi(
        prior.sample((N_TEST,)), simulator.run, summarise, chunk_size=100, verbose=False
    )

    x_reference = torch.as_tensor(
        summarise(simulator.run(THETA_REFERENCE)), dtype=torch.float32
    )[0]
    print(f"  reference features: "
          f"{dict(zip(CPG_FEATURE_NAMES, np.round(x_reference.numpy(), 3)))}", flush=True)

    t0 = time.perf_counter()
    posterior, _ = train_npe(prior, theta, x, seed=SEED, show_progress=False)
    train_seconds = time.perf_counter() - t0
    print(f"trained in {train_seconds:.1f}s", flush=True)

    evaluation = evaluate_posterior(
        posterior, theta_test, x_test, PRIOR_BOUNDS, PARAM_NAMES, N_POSTERIOR
    )
    sbc = simulation_based_calibration(posterior, theta_test, x_test, N_POSTERIOR, n_bins=10)
    ppc = posterior_predictive_check(
        posterior, x_reference, simulator.run, summarise, n_samples=200
    )

    # Degeneracy structure of the reference posterior.
    ref_samples = posterior.sample((5000,), x=x_reference, show_progress_bars=False).numpy()
    corr = np.corrcoef(ref_samples, rowvar=False)
    widths = np.array([PRIOR_BOUNDS[n][1] - PRIOR_BOUNDS[n][0] for n in PARAM_NAMES])
    relative_width = ref_samples.std(axis=0) / (widths / np.sqrt(12.0))
    triu = np.triu_indices(len(PARAM_NAMES), k=1)
    pairs = sorted(
        (
            {"pair": [PARAM_NAMES[i], PARAM_NAMES[j]], "correlation": float(corr[i, j])}
            for i, j in zip(*triu)
        ),
        key=lambda d: -abs(d["correlation"]),
    )

    np.save(RESULTS / "exp2_reference_posterior_samples.npy", ref_samples)
    np.save(RESULTS / "exp2_sbc_ranks.npy", sbc["ranks"])
    np.save(RESULTS / "exp2_ppc_summaries.npy", ppc["x_predictive"])

    out = {
        "experiment": "exp2_cpg_npe",
        "model": "two-cell half-centre CPG (7 parameters)",
        "parameter_names": list(PARAM_NAMES),
        "feature_names": list(CPG_FEATURE_NAMES),
        "prior_bounds": {k: list(v) for k, v in PRIOR_BOUNDS.items()},
        "simulator_config": {
            "dt_ms": config.dt,
            "duration_ms": config.duration,
            "transient_ms": config.transient,
            "i_inj": config.i_inj,
        },
        "seed": SEED,
        "budget": BUDGET,
        "n_valid": sim_budget.n_valid,
        "simulation": sim_budget.as_dict(),
        "train_seconds": train_seconds,
        "prior_predictive_regimes": regimes,
        "reference_theta": THETA_REFERENCE.ravel().tolist(),
        "reference_features": x_reference.numpy().tolist(),
        "n_test": int(theta_test.shape[0]),
        "normalised_error_median_overall": evaluation["normalised_error"]["median_overall"],
        "normalised_error_median_per_parameter":
            evaluation["normalised_error"]["median_per_parameter"],
        "shrinkage_median_per_parameter": evaluation["shrinkage"]["shrinkage_median"],
        "zscore_abs_median_per_parameter": evaluation["zscore"]["zscore_abs_median"],
        "coverage_levels": evaluation["coverage"]["credible_levels"],
        "coverage_pooled": evaluation["coverage"]["coverage_pooled"],
        "coverage_per_parameter": evaluation["coverage"]["coverage_per_parameter"],
        "sbc_chi2_pvals": sbc["chi2_pvals"],
        "reference_posterior_relative_width": relative_width.tolist(),
        "reference_posterior_correlations": pairs,
        "ppc_standardised_discrepancy": ppc["standardised_discrepancy"],
        "ppc_predictive_mean": ppc["predictive_mean"],
        "ppc_regimes": classify_regimes(ppc["x_predictive"]),
    }

    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / "exp2_cpg_npe.json"
    path.write_text(json.dumps(out, indent=2, default=float))
    print(f"wrote {path}", flush=True)
    print("relative posterior width per parameter:",
          dict(zip(PARAM_NAMES, np.round(relative_width, 3))), flush=True)
    print("strongest posterior correlation:", pairs[0], flush=True)
    return out


if __name__ == "__main__":
    main()
