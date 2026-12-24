"""Experiment 5: a diagnostic-driven repair of the summary statistics.

Experiment 1 reports near-zero posterior shrinkage for the intrinsic
current-noise amplitude ``sigma``: the posterior for that parameter is
essentially the prior. A point estimate would have reported *a* value for it and
said nothing about this.

The suspected cause is the statistic meant to carry it. ``v_rest_std`` is the
standard deviation of the membrane potential over the 10 ms before stimulus
onset, and over that window the trace also relaxes deterministically as the
gating variables settle from their initial values. The relaxation and the
stochastic fluctuation are conflated, and at small ``sigma`` the relaxation is
the larger of the two.

This experiment tests that explanation directly. The same simulated traces are
summarised two ways and a posterior is trained on each:

  * ``baseline``   - the library's seven Hodgkin-Huxley statistics, as in exp 1
  * ``detrended``  - the same seven, plus the standard deviation of the
                     pre-stimulus trace after a least-squares linear trend is
                     removed

Only the feature map differs; the traces, the prior, the test set, the network
and the seed are shared. If the explanation is right, shrinkage for ``sigma``
rises in the detrended condition and the other parameters are left alone.

Run:  python experiments/exp5_feature_ablation.py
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
from neuroinfer.inference import build_box_prior, evaluate_posterior, train_npe
from neuroinfer.models.hodgkin_huxley import PARAM_NAMES, PRIOR_BOUNDS, HHSimulator

LOWER = np.array([PRIOR_BOUNDS[n][0] for n in PARAM_NAMES])
UPPER = np.array([PRIOR_BOUNDS[n][1] for n in PARAM_NAMES])

BUDGET = 5_000
N_TEST = 200
N_POSTERIOR = 1_000
SEED = 20261213
CHUNK = 500
RESULTS = Path(__file__).resolve().parents[1] / "results"

SIGMA_INDEX = PARAM_NAMES.index("sigma")


def detrended_rest_std(traces: np.ndarray, dt: float, stim_start: float) -> np.ndarray:
    """Standard deviation of the pre-stimulus trace about its linear trend.

    Removing a straight line removes the bulk of the settling transient while
    leaving the stochastic fluctuation, which is what ``sigma`` controls.
    """
    traces = np.atleast_2d(np.asarray(traces, dtype=np.float64))
    i0 = int(stim_start / dt)
    pre = traces[:, :i0]
    t = np.arange(i0, dtype=np.float64)
    t = (t - t.mean()) / max(t.std(), 1e-12)
    # Least-squares slope on a centred, unit-variance regressor is a dot product.
    slope = (pre - pre.mean(axis=1, keepdims=True)) @ t / i0
    residual = pre - pre.mean(axis=1, keepdims=True) - slope[:, None] * t[None, :]
    return np.nan_to_num(residual.std(axis=1))


def summarise_both(traces: np.ndarray, cfg) -> tuple[np.ndarray, np.ndarray]:
    """Return (baseline, detrended) feature matrices for the same traces."""
    base = hh_summary_stats(
        traces, cfg.dt, cfg.stim_start, cfg.stim_end, cfg.spike_threshold
    )
    extra = detrended_rest_std(traces, cfg.dt, cfg.stim_start)[:, None]
    return base, np.concatenate([base, extra], axis=1)


def simulate_pair(theta: torch.Tensor, simulator: HHSimulator) -> tuple:
    """Simulate once, summarise twice, discarding traces chunk by chunk."""
    theta_np = np.asarray(theta, dtype=np.float64)
    base_rows, det_rows = [], []
    t0 = time.perf_counter()
    for start in range(0, theta_np.shape[0], CHUNK):
        chunk = theta_np[start : start + CHUNK]
        traces = simulator.run(chunk)
        b, d = summarise_both(traces, simulator.config)
        base_rows.append(b)
        det_rows.append(d)
        del traces
    wall = time.perf_counter() - t0
    base = np.concatenate(base_rows, axis=0)
    det = np.concatenate(det_rows, axis=0)
    finite = np.isfinite(base).all(axis=1) & np.isfinite(det).all(axis=1)
    return (
        torch.as_tensor(theta_np[finite], dtype=torch.float32),
        torch.as_tensor(base[finite], dtype=torch.float32),
        torch.as_tensor(det[finite], dtype=torch.float32),
        wall,
        int(finite.sum()),
    )


def flow_acceptance_rate(posterior, x_obs, n_draws: int = 20_000) -> float:
    """Fraction of raw flow proposals that fall inside the prior box.

    ``sbi``'s direct posterior samples by rejection against the prior support, so
    this fraction is the multiplier on every diagnostic that needs posterior
    samples. It is measured from the untruncated flow, bypassing the rejection
    loop, so it reports the proposal distribution rather than the accepted one.

    This is ONE observation. Acceptance varies by orders of magnitude across
    observations - in the run reported in the paper this probe returned a high
    rate while ``sbi`` raised its low-acceptance warning for a different test
    case in the same pass - so the figure characterises ``x_obs`` and not the
    run. A representative number would average over many held-out observations,
    which costs more flow samples than this probe is meant to spend.
    """
    with torch.no_grad():
        raw = posterior.posterior_estimator.sample(
            (n_draws,), condition=x_obs.reshape(1, -1)
        )
    raw = raw.reshape(-1, len(PARAM_NAMES)).numpy()
    inside = np.all((raw >= LOWER) & (raw <= UPPER), axis=1)
    return float(inside.mean())


def main() -> dict:
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    simulator = HHSimulator(seed=SEED)
    prior = build_box_prior(PRIOR_BOUNDS, PARAM_NAMES)

    print("Simulating shared test set ...", flush=True)
    theta_test, x_test_base, x_test_det, test_wall, n_test = simulate_pair(
        prior.sample((N_TEST,)), simulator
    )
    print(f"  {n_test} valid test cases in {test_wall:.1f}s", flush=True)

    print(f"Simulating training set ({BUDGET}) ...", flush=True)
    theta, x_base, x_det, train_wall, n_valid = simulate_pair(
        prior.sample((BUDGET,)), simulator
    )
    print(
        f"  {n_valid} valid at {n_valid / train_wall:.0f} sims/s",
        flush=True,
    )

    out: dict = {
        "experiment": "exp5_feature_ablation",
        "question": (
            "Is the near-zero shrinkage for sigma a property of the model, or of "
            "the statistic meant to carry it?"
        ),
        "budget": BUDGET,
        "n_test": n_test,
        "n_valid": n_valid,
        "seed": SEED,
        "parameter_names": list(PARAM_NAMES),
        "sigma_index": SIGMA_INDEX,
        "conditions": {},
    }

    for name, x_train, x_eval, features in (
        ("baseline", x_base, x_test_base, list(HH_FEATURE_NAMES)),
        (
            "detrended",
            x_det,
            x_test_det,
            [*HH_FEATURE_NAMES, "v_rest_std_detrended"],
        ),
    ):
        print(f"Training on {name} features ({x_train.shape[1]}) ...", flush=True)
        torch.manual_seed(SEED)
        t0 = time.perf_counter()
        posterior, _ = train_npe(prior, theta, x_train, seed=SEED, show_progress=False)
        secs = time.perf_counter() - t0
        # Time the diagnostic pass separately: posterior sampling under
        # rejection, not training, is what dominates wall-clock at these budgets,
        # and a user planning a sweep should be able to see that.
        t1 = time.perf_counter()
        ev = evaluate_posterior(
            posterior, theta_test, x_eval, PRIOR_BOUNDS, PARAM_NAMES, N_POSTERIOR
        )
        eval_seconds = time.perf_counter() - t1
        shrink = ev["shrinkage"]["shrinkage_median"]
        err = ev["normalised_error"]["median_per_parameter"]
        try:
            acceptance = flow_acceptance_rate(posterior, x_eval[0])
        except Exception as exc:  # noqa: BLE001 - recorded, not raised
            acceptance = None
            print(f"  acceptance-rate probe unavailable: {exc}", flush=True)

        out["conditions"][name] = {
            "flow_acceptance_rate": acceptance,
            "feature_names": features,
            "n_features": int(x_train.shape[1]),
            "train_seconds": secs,
            "diagnostic_seconds": eval_seconds,
            "shrinkage_median_per_parameter": shrink,
            "normalised_error_median_per_parameter": err,
            "normalised_error_median_overall": ev["normalised_error"]["median_overall"],
            "sigma_shrinkage": shrink[SIGMA_INDEX],
            "sigma_normalised_error": err[SIGMA_INDEX],
        }
        print(
            f"  trained in {secs:.0f}s, diagnostics {eval_seconds:.0f}s "
            f"| sigma shrinkage {shrink[SIGMA_INDEX]:.3f} "
            f"| sigma error {err[SIGMA_INDEX]:.3f} "
            f"| overall error {ev['normalised_error']['median_overall']:.3f}"
            + (f" | flow acceptance {acceptance:.3f}" if acceptance is not None else ""),
            flush=True,
        )

    b = out["conditions"]["baseline"]
    d = out["conditions"]["detrended"]
    out["sigma_shrinkage_gain"] = d["sigma_shrinkage"] - b["sigma_shrinkage"]
    # Largest change to any parameter other than sigma, as a check that the added
    # statistic did not simply perturb everything.
    others = [
        abs(d["shrinkage_median_per_parameter"][i] - b["shrinkage_median_per_parameter"][i])
        for i in range(len(PARAM_NAMES))
        if i != SIGMA_INDEX
    ]
    out["max_other_shrinkage_change"] = max(others)

    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "exp5_feature_ablation.json", "w") as fh:
        json.dump(out, fh, indent=2)
    print(
        f"\nsigma shrinkage {b['sigma_shrinkage']:.3f} -> {d['sigma_shrinkage']:.3f} "
        f"(largest change elsewhere {out['max_other_shrinkage_change']:.3f})",
        flush=True,
    )
    return out


if __name__ == "__main__":
    main()
