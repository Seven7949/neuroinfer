"""A five-minute tour of neuroinfer.

Trains a small posterior for the Hodgkin-Huxley model, checks it, and sorts a
short synthetic recording. Deliberately small budgets: this is a smoke test of
the whole workflow, not a scientific run. For real numbers see experiments/.

    python examples/quickstart.py
"""

from __future__ import annotations

import warnings

warnings.filterwarnings("ignore")

import numpy as np
import torch

from neuroinfer.features import hh_summary_stats
from neuroinfer.inference import build_box_prior, evaluate_posterior, simulate_for_sbi, train_npe
from neuroinfer.models.hodgkin_huxley import PARAM_NAMES, PRIOR_BOUNDS, HHSimulator
from neuroinfer.sorting import (
    SortingPipeline,
    SyntheticConfig,
    compare_to_ground_truth,
    make_ground_truth_recording,
)


def inference_tour() -> None:
    print("=" * 62)
    print("1. Inferring Hodgkin-Huxley parameters")
    print("=" * 62)

    torch.manual_seed(0)
    simulator = HHSimulator(seed=0)
    prior = build_box_prior(PRIOR_BOUNDS, PARAM_NAMES)

    theta, x, budget = simulate_for_sbi(
        prior.sample((2000,)), simulator.run, hh_summary_stats, chunk_size=500, verbose=False
    )
    print(f"   simulated {budget.n_valid} traces at "
          f"{budget.simulations_per_second:.0f} sims/s")

    posterior, _ = train_npe(prior, theta, x, seed=0)
    print("   trained a neural spline flow")

    truth = np.array([[50.0, 5.0, 0.1, 0.07, 1000.0, -60.0, 0.01, -70.0]])
    observation = torch.as_tensor(
        hh_summary_stats(simulator.run(truth)), dtype=torch.float32
    )[0]
    samples = posterior.sample((2000,), x=observation, show_progress_bars=False).numpy()

    print("\n   posterior mean vs truth:")
    for name, mean, true in zip(PARAM_NAMES, samples.mean(axis=0), truth[0]):
        print(f"     {name:>10}: {mean:9.3f}  (true {true:9.3f})")

    theta_test, x_test, _ = simulate_for_sbi(
        prior.sample((40,)), simulator.run, hh_summary_stats, chunk_size=40, verbose=False
    )
    evaluation = evaluate_posterior(
        posterior, theta_test, x_test, PRIOR_BOUNDS, PARAM_NAMES, n_posterior_samples=300
    )
    print("\n   calibration check (nominal -> empirical):")
    for level, cov in zip(evaluation["coverage"]["credible_levels"],
                          evaluation["coverage"]["coverage_pooled"]):
        print(f"     {level:.2f} -> {cov:.3f}")
    print(f"   median normalised error: "
          f"{evaluation['normalised_error']['median_overall']:.3f} "
          f"(uninformative = {evaluation['normalised_error']['uninformative_baseline']})")


def sorting_tour() -> None:
    print()
    print("=" * 62)
    print("2. Sorting a synthetic recording")
    print("=" * 62)

    recording, truth = make_ground_truth_recording(
        SyntheticConfig(duration_s=20.0, num_channels=16, num_units=6, seed=0)
    )
    pipeline = SortingPipeline(output_dir="runs/quickstart", sorter_name="spykingcircus2")
    run = pipeline.run(recording)

    if run.error:
        print(f"   pipeline failed: {run.error}")
        return

    scored = compare_to_ground_truth(truth, pipeline.sorting)
    print(f"   {run.n_units_raw} units sorted, {run.n_units_curated} survive curation")
    print(f"   mean accuracy {scored['accuracy_mean']:.3f} "
          f"(precision {scored['precision_mean']:.3f}, recall {scored['recall_mean']:.3f})")
    print(f"   well detected: {scored['categories'].get('num_well_detected', 0)}"
          f"/{scored['n_ground_truth_units']}")
    for stage, seconds in run.timings.items():
        print(f"     {stage:>14}: {seconds:6.1f} s")


if __name__ == "__main__":
    inference_tour()
    sorting_tour()
    print("\nDone. See docs/tutorials/ for the full walkthroughs.")
