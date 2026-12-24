"""Experiment 1: neural posterior estimation for the Hodgkin-Huxley model.

Measures how posterior quality depends on the simulation budget, using a single
held-out test set shared across budgets so the comparison is like-for-like.

Reported per budget:
  * normalised posterior-mean error (prior-range units; 0.25 = uninformative)
  * posterior shrinkage relative to the prior
  * empirical coverage of central credible intervals
  * simulation-based calibration rank uniformity (chi-square p-values)
  * wall-clock cost of simulation and training

Run:  python experiments/exp1_hh_npe.py
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import numpy as np
import torch

warnings.filterwarnings("ignore")

from neuroinfer.features import HH_FEATURE_NAMES, hh_summary_stats
from neuroinfer.inference import (
    build_box_prior,
    evaluate_posterior,
    load_posterior,
    posterior_predictive_check,
    save_posterior,
    simulate_for_sbi,
    simulation_based_calibration,
    train_npe,
)
from neuroinfer.models.hodgkin_huxley import PARAM_NAMES, PRIOR_BOUNDS, HHSimulator

BUDGETS = (1_000, 5_000, 20_000)
N_TEST = 200
N_POSTERIOR = 1_000
SEED = 20261213
RESULTS = Path(__file__).resolve().parents[1] / "results"

#: Reference parameters producing a regular spike train (used for the
#: posterior-predictive check and the example posterior).
THETA_REFERENCE = np.array([[50.0, 5.0, 0.1, 0.07, 1000.0, -60.0, 0.01, -70.0]])


def _json_default(obj):
    """Serialise the numpy values the diagnostic helpers return.

    ``evaluate_posterior`` returns the per-test-case arrays alongside their
    summaries, and those are what a stage cache has to round-trip.
    """
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, np.bool_):
        return bool(obj)
    return float(obj)


def main() -> dict:
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    simulator = HHSimulator(seed=SEED)
    prior = build_box_prior(PRIOR_BOUNDS, PARAM_NAMES)
    print("Generating shared held-out test set ...", flush=True)
    theta_test, x_test, test_budget = simulate_for_sbi(
        prior.sample((N_TEST,)), simulator.run, hh_summary_stats, chunk_size=200, verbose=False
    )

    x_reference = torch.as_tensor(
        hh_summary_stats(simulator.run(THETA_REFERENCE)), dtype=torch.float32
    )[0]

    # Resume support. The diagnostic pass at the largest budget costs more
    # wall-clock than the training it follows, and a sweep that loses a trained
    # network to a timeout has to pay for it twice. Completed budgets are read
    # back from the record and skipped; a trained-but-undiagnosed posterior is
    # read back from disk and its diagnostics re-run.
    record_path = RESULTS / "exp1_hh_npe.json"
    previous: dict = {}
    if record_path.exists():
        previous = json.loads(record_path.read_text())

    out: dict = {
        "experiment": "exp1_hh_npe",
        "model": "Hodgkin-Huxley (8 parameters, Pospischil formulation)",
        "feature_names": list(HH_FEATURE_NAMES),
        "parameter_names": list(PARAM_NAMES),
        "prior_bounds": {k: list(v) for k, v in PRIOR_BOUNDS.items()},
        "seed": SEED,
        "n_test": int(theta_test.shape[0]),
        "n_posterior_samples": N_POSTERIOR,
        "reference_theta": THETA_REFERENCE.ravel().tolist(),
        "reference_summary": x_reference.numpy().tolist(),
        "test_set_simulation": test_budget.as_dict(),
        "budgets": dict(previous.get("budgets", {})),
        # Carried forward explicitly: a run that skips every budget still
        # rewrites the record, and dropping this would strand the posteriors
        # on disk with no recorded training cost.
        "train_seconds_cache": dict(previous.get("train_seconds_cache", {})),
    }

    # The held-out set is regenerated from the seed on every run. If a resumed
    # run produced a different one, the budgets would no longer be comparable,
    # so this is checked rather than assumed.
    if previous.get("reference_summary") is not None:
        before = np.asarray(previous["reference_summary"], dtype=np.float64)
        now = x_reference.numpy().astype(np.float64)
        if not np.allclose(before, now, rtol=1e-6, atol=1e-8):
            raise SystemExit(
                "Reference observation differs from the stored record: the "
                "resumed run would not be comparable with the completed "
                "budgets. Delete results/exp1_hh_npe.json to start over."
            )
        print("  resumed: reference observation matches stored record", flush=True)

    for budget in BUDGETS:
        if str(budget) in out["budgets"]:
            print(f"\n=== budget {budget}: already recorded, skipping ===", flush=True)
            continue
        print(f"\n=== budget {budget} ===", flush=True)

        posterior_path = RESULTS / f"exp1_posterior_{budget}.pkl"
        cached = posterior_path.exists()

        theta, x, sim_budget = simulate_for_sbi(
            prior.sample((budget,)), simulator.run, hh_summary_stats,
            chunk_size=1000, verbose=False,
        )
        print(f"  simulated {sim_budget.n_valid}/{budget} valid "
              f"at {sim_budget.simulations_per_second:.0f} sims/s", flush=True)

        if cached:
            posterior = load_posterior(posterior_path)
            train_seconds = float(
                previous.get("train_seconds_cache", {}).get(str(budget), float("nan"))
            )
            best_val = [None]
            print(f"  loaded trained posterior from {posterior_path.name}", flush=True)
        else:
            t0 = time.perf_counter()
            posterior, summary = train_npe(
                prior, theta, x, seed=SEED, show_progress=False
            )
            train_seconds = time.perf_counter() - t0
            best_val = summary.get("best_validation_loss", [None])
            print(f"  trained in {train_seconds:.1f}s", flush=True)
            save_posterior(posterior, posterior_path)
            # Record the training cost next to the posterior so a resumed run
            # reports the real figure rather than the cost of reloading it.
            cache = dict(previous.get("train_seconds_cache", {}))
            cache[str(budget)] = train_seconds
            out["train_seconds_cache"] = cache
            previous["train_seconds_cache"] = cache
            record_path.write_text(json.dumps(out, indent=2, default=float))

        # Each diagnostic stage is cached on completion. The three stages below
        # each cost more than the training they follow at the largest budget, so
        # a run interrupted in the third should not repeat the first two.
        eval_path = RESULTS / f"exp1_eval_{budget}.json"
        if eval_path.exists():
            evaluation = json.loads(eval_path.read_text())
            print("  loaded cached evaluation", flush=True)
        else:
            print("  evaluating posterior ...", flush=True)
            evaluation = evaluate_posterior(
                posterior, theta_test, x_test, PRIOR_BOUNDS, PARAM_NAMES, N_POSTERIOR
            )
            eval_path.write_text(json.dumps(evaluation, indent=2, default=_json_default))

        err, shr, cov = (
            evaluation["normalised_error"],
            evaluation["shrinkage"],
            evaluation["coverage"],
        )
        shr = {**shr, **evaluation["zscore"]}

        sbc_ranks_path = RESULTS / f"exp1_sbc_ranks_{budget}.npy"
        sbc_pvals_path = RESULTS / f"exp1_sbc_pvals_{budget}.json"
        if sbc_ranks_path.exists() and sbc_pvals_path.exists():
            sbc = {
                "ranks": np.load(sbc_ranks_path),
                "chi2_pvals": json.loads(sbc_pvals_path.read_text()),
            }
            print("  loaded cached calibration ranks", flush=True)
        else:
            print("  running simulation-based calibration ...", flush=True)
            sbc = simulation_based_calibration(
                posterior, theta_test, x_test, N_POSTERIOR, n_bins=20
            )
            np.save(sbc_ranks_path, sbc["ranks"])
            sbc_pvals_path.write_text(
                json.dumps(list(map(float, sbc["chi2_pvals"])), indent=2)
            )

        print("  posterior-predictive check ...", flush=True)
        ppc = posterior_predictive_check(
            posterior, x_reference, simulator.run, hh_summary_stats, n_samples=200
        )

        out["budgets"][str(budget)] = {
            "n_valid": sim_budget.n_valid,
            "simulation": sim_budget.as_dict(),
            "train_seconds": train_seconds,
            "best_validation_log_prob": best_val[-1] if best_val and best_val[0] is not None else None,
            "normalised_error_median_overall": err["median_overall"],
            "normalised_error_median_per_parameter": err["median_per_parameter"],
            "shrinkage_median_per_parameter": shr["shrinkage_median"],
            "zscore_abs_median_per_parameter": shr["zscore_abs_median"],
            "coverage_levels": cov["credible_levels"],
            "coverage_pooled": cov["coverage_pooled"],
            "coverage_per_parameter": cov["coverage_per_parameter"],
            "coverage_standard_error": cov["standard_error"],
            "sbc_chi2_pvals": sbc["chi2_pvals"],
            "ppc_standardised_discrepancy": ppc["standardised_discrepancy"],
            "ppc_predictive_mean": ppc["predictive_mean"],
        }

        if budget == max(BUDGETS):
            samples = posterior.sample(
                (5000,), x=x_reference, show_progress_bars=False
            ).numpy()
            np.save(RESULTS / "exp1_reference_posterior_samples.npy", samples)
            np.save(RESULTS / "exp1_ppc_summaries.npy", ppc["x_predictive"])

        print(f"  normalised error {err['median_overall']:.3f} | "
              f"coverage@0.9 {cov['coverage_pooled'][2]:.3f} | "
              f"shrinkage {np.median(shr['shrinkage_median']):.3f}", flush=True)

        # Write after every budget rather than once at the end: a sweep that
        # takes half an hour should not lose completed conditions if a later
        # one fails.
        RESULTS.mkdir(parents=True, exist_ok=True)
        record_path.write_text(json.dumps(out, indent=2, default=float))

    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / "exp1_hh_npe.json"
    path.write_text(json.dumps(out, indent=2, default=float))
    print(f"\nwrote {path}", flush=True)
    return out


if __name__ == "__main__":
    main()
