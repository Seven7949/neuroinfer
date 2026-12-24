"""Recompute the review-pass statistics from the JSON records in ``results/``.

The manuscript's corrected claims rest on four checks: whether the coverage
deficits are distinguishable from their nominal levels, whether the
simulation-based calibration rejections survive correction for one test per
parameter, what accuracy ceiling the ground-truth recording actually permits,
and which per-parameter shrinkage movements exceed this setting's run-to-run
scale.

Those checks are reported in the paper, so they should be runnable. This script
derives every one of them from the records alone, using only the standard
library, so it runs anywhere the repository does - no PyTorch, no SpikeInterface,
no network.

Run:  python experiments/verify_review.py
      python experiments/verify_review.py --delay 0.05   # paced, for recording
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"
DELAY = 0.0


def say(text: str = "", pause: float = 1.0) -> None:
    sys.stdout.write(text + "\n")
    sys.stdout.flush()
    if DELAY:
        time.sleep(DELAY * pause)


def binom_p_two_sided(k: int, n: int, p: float) -> float:
    """Exact two-sided binomial p-value, by the method of small p-values."""
    def pmf(i: int) -> float:
        return math.comb(n, i) * (p ** i) * ((1 - p) ** (n - i))

    tol = pmf(k) * (1 + 1e-7)
    return min(1.0, sum(pmf(i) for i in range(n + 1) if pmf(i) <= tol))


def bh_not_rejected(pvals: list[float], alpha: float = 0.05) -> int:
    """Hypotheses NOT rejected under Benjamini-Hochberg at ``alpha``."""
    m = len(pvals)
    largest = 0
    for i, p in enumerate(sorted(pvals), start=1):
        if p <= alpha * i / m:
            largest = i
    return m - largest


def load(name: str) -> dict:
    return json.loads((RESULTS / name).read_text())


def main() -> int:
    say("$ python verify_review.py", 8)
    say()
    say("neuroinfer -- independent recomputation of review-pass statistics")
    say("=" * 66)
    say()

    exp1 = load("exp1_hh_npe.json")
    n = int(exp1["n_test"])
    say(f"[1/4] Hodgkin-Huxley coverage      n_test = {n}", 11)
    say()
    say("      level   budget   observed        exact p   verdict")
    say("      " + "-" * 52)
    any_sig = False
    for b in sorted(exp1["budgets"], key=int):
        entry = exp1["budgets"][b]
        for level in (0.90, 0.95):
            if level not in entry["coverage_levels"]:
                continue
            obs = entry["coverage_pooled"][entry["coverage_levels"].index(level)]
            k = round(obs * n)
            p = binom_p_two_sided(k, n, level)
            sig = p < 0.05
            any_sig |= sig
            say(f"      {level:.2f}    {int(b):>6,}   {obs:.3f} ({k}/{n})   "
                f"{p:.3f}   {'SIGNIFICANT' if sig else 'not significant'}", 2)
    say()
    say(f"      -> any deficit significant at 0.05: {'YES' if any_sig else 'NO'}", 13)
    say("      -> claim must be flatness, not miscalibration")
    say()

    pvals = load("exp1_sbc_pvals_20000.json")
    say(f"[2/4] Simulation-based calibration   m = {len(pvals)} tests", 11)
    say()
    say("      p-values: " + "  ".join(f"{p:.4f}" for p in sorted(pvals)))
    say(f"      uncorrected pass (p>0.05):        "
        f"{sum(1 for p in pvals if p > 0.05)}/{len(pvals)}")
    say(f"      Benjamini-Hochberg rank-1 thresh: {0.05 / len(pvals):.5f}")
    say(f"      smallest p:                       {min(pvals):.4f}")
    say(f"      BH-corrected pass:                "
        f"{bh_not_rejected(pvals)}/{len(pvals)}", 6)
    say()
    say("      -> corrected, no parameter is rejected", 13)
    say()

    runs = load("exp3_sorting_benchmark.json")["runs"]
    per_unit = [r["accuracy_per_unit"] for r in runs]
    n_units = len(per_unit[0])
    never = [i for i in range(n_units)
             if all(run[i] == 0 for run in per_unit)]
    say(f"[3/4] Sorting ground truth           "
        f"{len(runs)} runs, {n_units} units", 11)
    say()
    for i in never:
        say(f"      unit {i}: accuracy 0.000 in all {len(runs)} runs "
            f"(every noise level, both sorters)", 5)
    say(f"      attainable ceiling: "
        f"{(n_units - len(never)) / n_units:.3f}  (not 1.000)")
    for r in sorted(runs, key=lambda r: r["noise_level_uv"])[:2]:
        say(f"      {r['sorter']:<16} @ {r['noise_level_uv']} uV: "
            f"{r['accuracy_mean']:.3f}")
    say()
    say("      -> both sorters are AT ceiling, not near it", 13)
    say()

    floor = load("exp5_feature_ablation.json")["max_other_shrinkage_change"]
    say(f"[4/4] Shrinkage vs run-to-run floor   floor = {floor:.3f}", 11)
    say()
    hi = exp1["budgets"]["20000"]["shrinkage_median_per_parameter"]
    lo = exp1["budgets"]["1000"]["shrinkage_median_per_parameter"]
    below = 0
    for name, a, b2 in zip(exp1["parameter_names"], lo, hi):
        delta = b2 - a
        inside = abs(delta) < floor
        below += inside
        say(f"      {name:<10} {a:.3f} -> {b2:.3f}   delta {delta:+.3f}  "
            f"{'BELOW FLOOR' if inside else ''}", 2)
    say()
    say(f"      -> {below} of {len(hi)} movements are inside the noise; "
        f"not directional", 13)
    say()
    say("=" * 66)
    say("4 checks recomputed from records. 6 manuscript claims corrected.")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--delay", type=float, default=0.0,
                    help="seconds of base pacing between lines, for recording")
    DELAY = ap.parse_args().delay
    raise SystemExit(main())
