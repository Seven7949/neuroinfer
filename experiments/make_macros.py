"""Generate ``paper/results_macros.tex`` from the JSON records in ``results/``.

Every numeric value quoted in the paper is defined here as a LaTeX macro read
straight from an experiment's output. Nothing is transcribed by hand, so a
re-run of the experiments updates the manuscript's numbers without anyone
editing prose - and a number that has no backing record fails loudly at build
time instead of silently going stale.

Run:  python experiments/make_macros.py
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = ROOT / "paper" / "results_macros.tex"

MISSING = r"\textbf{??}"


def fmt(value, places: int = 3) -> str:
    """Format a number for LaTeX.

    Negative values are wrapped in math mode so they typeset with a real minus
    sign; a bare "-" in text mode renders as a hyphen, which in a results
    sentence reads as a dash rather than a sign.
    """
    if value is None:
        return MISSING
    text = f"{value:.{places}f}"
    if text.startswith("-"):
        return f"${text}$"
    return text


def pct(value, places: int = 1) -> str:
    if value is None:
        return MISSING
    return f"{value * 100:.{places}f}\\%"


def binom_p_two_sided(k: int, n: int, p: float) -> float:
    """Exact two-sided binomial p-value, by the method of small p-values.

    Standard library only: the paper's macros are generated on whatever
    interpreter is to hand, and depending on SciPy here would make the
    manuscript unbuildable on a machine that can still run the experiments.
    """
    from math import comb

    def pmf(i: int) -> float:
        return comb(n, i) * (p ** i) * ((1 - p) ** (n - i))

    observed = pmf(k)
    # Floating-point slack, or the observed outcome itself can be excluded.
    tol = observed * (1 + 1e-7)
    return min(1.0, sum(pmf(i) for i in range(n + 1) if pmf(i) <= tol))


def wilson_ci(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Wilson score interval, which behaves near 0 and 1 where Wald does not."""
    if n == 0:
        return (0.0, 1.0)
    phat = k / n
    denom = 1 + z * z / n
    centre = (phat + z * z / (2 * n)) / denom
    half = z * ((phat * (1 - phat) / n + z * z / (4 * n * n)) ** 0.5) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def bh_not_rejected(pvals: list, alpha: float = 0.05) -> int:
    """Count hypotheses NOT rejected under Benjamini-Hochberg at ``alpha``.

    Rank uniformity is tested once per parameter, so the per-parameter 0.05
    level is not the level of the family. Reporting an uncorrected count
    overstates the evidence for miscalibration in proportion to the number of
    parameters.
    """
    m = len(pvals)
    if m == 0:
        return 0
    ordered = sorted(pvals)
    largest_k = 0
    for i, p in enumerate(ordered, start=1):
        if p <= alpha * i / m:
            largest_k = i
    return m - largest_k


def load(name: str) -> dict | None:
    path = RESULTS / name
    if not path.exists():
        print(f"  missing: {name}")
        return None
    return json.loads(path.read_text())


def count_tests() -> str:
    """Count collected tests so the paper cannot overstate its test suite."""
    try:
        proc = subprocess.run(
            ["python3", "-m", "pytest", "--collect-only", "-q", str(ROOT / "tests")],
            capture_output=True, text=True, timeout=300, cwd=ROOT, check=False,
        )
        for line in reversed(proc.stdout.strip().splitlines()):
            if "test" in line and ("collected" in line or "tests" in line):
                digits = "".join(c for c in line.split()[0] if c.isdigit())
                if digits:
                    return digits
    except Exception as exc:  # noqa: BLE001 - a build helper must never fail the build
        print(f"  test count unavailable: {exc}")
    return MISSING


def main() -> None:
    macros: dict[str, str] = {}

    # ---------------- experiment 1: Hodgkin-Huxley -------------------------
    exp1 = load("exp1_hh_npe.json")
    if exp1:
        budgets = sorted(exp1["budgets"], key=int)
        lo, hi = budgets[0], budgets[-1]
        names = {"1000": "OneK", "5000": "FiveK", "20000": "TwentyK"}

        for b in budgets:
            tag = names.get(b, b)
            entry = exp1["budgets"][b]
            macros[f"hhErr{tag}"] = fmt(entry["normalised_error_median_overall"])
            levels = entry["coverage_levels"]
            pooled = entry["coverage_pooled"]
            for level, value in zip(levels, pooled):
                key = {0.5: "Fifty", 0.68: "SixtyEight", 0.9: "Ninety", 0.95: "NinetyFive"}
                if level in key:
                    macros[f"hhCov{key[level]}{tag}"] = fmt(value)
            macros[f"hhShrink{tag}"] = fmt(
                sorted(entry["shrinkage_median_per_parameter"])[
                    len(entry["shrinkage_median_per_parameter"]) // 2
                ]
            )
            macros[f"hhTrainSec{tag}"] = fmt(entry["train_seconds"], 0)
            macros[f"hhSimRate{tag}"] = fmt(
                entry["simulation"]["simulations_per_second"], 0
            )

        macros["hhBudgetLo"] = f"{int(lo):,}".replace(",", "{,}")
        macros["hhBudgetHi"] = f"{int(hi):,}".replace(",", "{,}")
        macros["hhNTest"] = str(exp1["n_test"])
        macros["hhNParams"] = str(len(exp1["parameter_names"]))

        # Count parameters whose SBC rank uniformity is not rejected at 0.05.
        pvals = exp1["budgets"][hi]["sbc_chi2_pvals"]
        macros["hhSbcPassCount"] = str(sum(1 for p in pvals if p > 0.05))
        macros["hhSbcTotal"] = str(len(pvals))
        macros["hhSbcMinP"] = fmt(min(pvals))
        # Family-wise view: one rank-uniformity test per parameter means the
        # uncorrected count is not the count a reader should act on.
        macros["hhSbcPassCountBH"] = str(bh_not_rejected(pvals))
        macros["hhSbcBhCrit"] = f"{0.05 / len(pvals):.5f}"

        # Is each coverage deficit distinguishable from its nominal level at
        # this test-set size? Stating the interval stops a three-point gap
        # being read as a finding when it is inside the noise.
        n_test = int(exp1["n_test"])
        for b in budgets:
            tag = names.get(b, b)
            entry_b = exp1["budgets"][b]
            for level, label in ((0.9, "Ninety"), (0.95, "NinetyFive")):
                if level not in entry_b["coverage_levels"]:
                    continue
                obs = entry_b["coverage_pooled"][
                    entry_b["coverage_levels"].index(level)
                ]
                k = round(obs * n_test)
                lo_ci, hi_ci = wilson_ci(k, n_test)
                macros[f"hhCov{label}{tag}P"] = fmt(
                    binom_p_two_sided(k, n_test, level)
                )
                macros[f"hhCov{label}{tag}CI"] = (
                    f"[{lo_ci:.3f}, {hi_ci:.3f}]"
                )
        macros["hhCovAnySignificant"] = (
            "yes" if any(
                binom_p_two_sided(
                    round(
                        exp1["budgets"][b]["coverage_pooled"][
                            exp1["budgets"][b]["coverage_levels"].index(level)
                        ] * n_test
                    ), n_test, level,
                ) < 0.05
                for b in budgets
                for level in (0.9, 0.95)
                if level in exp1["budgets"][b]["coverage_levels"]
            ) else "no"
        )

        shrink = exp1["budgets"][hi]["shrinkage_median_per_parameter"]
        macros["hhShrinkMax"] = fmt(max(shrink), 2)
        macros["hhShrinkMin"] = fmt(min(shrink), 2)
        best = exp1["parameter_names"][shrink.index(max(shrink))]
        macros["hhBestParam"] = best.replace("_", r"\_")
        worst = exp1["parameter_names"][shrink.index(min(shrink))]
        macros["hhWorstParam"] = worst.replace("_", r"\_")

        # Per-parameter shrinkage and error at the smallest and largest budgets,
        # so prose can name a specific parameter without a hand-typed number.
        def camel(name: str) -> str:
            return "".join(part.capitalize() for part in name.split("_"))

        for i, pname in enumerate(exp1["parameter_names"]):
            cam = camel(pname)
            for tag, b in (("Lo", lo), ("Hi", hi)):
                entry_b = exp1["budgets"][b]
                macros[f"hhShrink{cam}{tag}"] = fmt(
                    entry_b["shrinkage_median_per_parameter"][i]
                )
                macros[f"hhErr{cam}{tag}"] = fmt(
                    entry_b["normalised_error_median_per_parameter"][i]
                )
        # How many parameters the observation barely constrains at all.
        macros["hhShrinkWeakCount"] = str(sum(1 for s_ in shrink if s_ < 0.2))
        macros["hhShrinkStrongCount"] = str(sum(1 for s_ in shrink if s_ > 0.5))

    # ---------------- experiment 2: CPG ------------------------------------
    exp2 = load("exp2_cpg_npe.json")
    if exp2:
        regimes = exp2["prior_predictive_regimes"]
        macros["cpgBurstFrac"] = pct(regimes["alternating_bursting_fraction"])
        macros["cpgAnyRhythmFrac"] = pct(regimes["any_rhythm_fraction"])
        macros["cpgMedianPeriod"] = fmt(regimes["median_period_ms_bursting"], 0)
        macros["cpgMedianSpikes"] = fmt(regimes["median_spikes_per_burst_bursting"], 1)
        macros["cpgBudget"] = f"{exp2['budget']:,}".replace(",", "{,}")
        macros["cpgNTest"] = str(exp2["n_test"])
        macros["cpgErr"] = fmt(exp2["normalised_error_median_overall"])
        macros["cpgSimRate"] = fmt(exp2["simulation"]["simulations_per_second"], 1)

        levels, pooled = exp2["coverage_levels"], exp2["coverage_pooled"]
        for level, value in zip(levels, pooled):
            key = {0.5: "Fifty", 0.68: "SixtyEight", 0.9: "Ninety", 0.95: "NinetyFive"}
            if level in key:
                macros[f"cpgCov{key[level]}"] = fmt(value)

        widths = exp2["reference_posterior_relative_width"]
        names = exp2["parameter_names"]
        constrained = [n for n, w in zip(names, widths) if w < 0.6]
        macros["cpgConstrainedCount"] = str(len(constrained))
        macros["cpgConstrainedNames"] = ", ".join(
            n.replace("_", r"\_") for n in constrained
        ) or "none"
        macros["cpgNarrowest"] = fmt(min(widths), 2)
        macros["cpgWidest"] = fmt(max(widths), 2)
        macros["cpgNarrowestParam"] = names[widths.index(min(widths))].replace("_", r"\_")
        macros["cpgWidestParam"] = names[widths.index(max(widths))].replace("_", r"\_")

        macros["cpgPpcBurstFrac"] = pct(
            exp2["ppc_regimes"]["alternating_bursting_fraction"]
        )
        pv = exp2["sbc_chi2_pvals"]
        macros["cpgSbcPassCount"] = str(sum(1 for q in pv if q > 0.05))
        macros["cpgSbcTotal"] = str(len(pv))
        macros["cpgSbcPassCountBH"] = str(bh_not_rejected(pv))
        cpg_n = int(exp2["n_test"])
        if 0.9 in levels:
            k_cpg = round(pooled[levels.index(0.9)] * cpg_n)
            macros["cpgCovNinetyP"] = fmt(binom_p_two_sided(k_cpg, cpg_n, 0.9))
            lo_ci, hi_ci = wilson_ci(k_cpg, cpg_n)
            macros["cpgCovNinetyCI"] = f"[{lo_ci:.3f}, {hi_ci:.3f}]"

        top = exp2["reference_posterior_correlations"][0]
        # Math mode: a signed correlation printed in text mode renders its sign
        # as a hyphen.
        macros["cpgTopCorr"] = f"${top['correlation']:+.2f}$"
        macros["cpgTopPair"] = " and ".join(
            p.replace("_", r"\_") for p in top["pair"]
        )

        ref = dict(zip(exp2["feature_names"], exp2["reference_features"]))
        macros["cpgRefPeriod"] = fmt(ref.get("burst_period"), 0)
        macros["cpgRefDuty"] = fmt(ref.get("duty_cycle"), 2)
        macros["cpgRefPhase"] = fmt(ref.get("phase_lag"), 2)
        macros["cpgRefSpikes"] = fmt(ref.get("spikes_per_burst"), 1)

    # ---------------- experiment 3: sorting --------------------------------
    exp3 = load("exp3_sorting_benchmark.json")
    if exp3:
        runs = [r for r in exp3["runs"] if r.get("error") is None]
        macros["sortNRuns"] = str(len(runs))
        macros["sortSIVersion"] = exp3.get("spikeinterface_version", MISSING)
        macros["sortDuration"] = fmt(exp3["recording"]["duration_s"], 0)
        macros["sortChannels"] = str(exp3["recording"]["num_channels"])
        macros["sortUnits"] = str(exp3["recording"]["num_units"])
        macros["sortNoiseLo"] = fmt(min(exp3["noise_levels_uv"]), 1)
        macros["sortNoiseHi"] = fmt(max(exp3["noise_levels_uv"]), 1)

        tags = {"spykingcircus2": "SC", "tridesclous2": "TDC"}
        for sorter, tag in tags.items():
            rows = sorted((r for r in runs if r["sorter"] == sorter),
                          key=lambda r: r["noise_level_uv"])
            if not rows:
                continue
            macros[f"sort{tag}AccBest"] = fmt(max(r["accuracy_mean"] for r in rows))
            macros[f"sort{tag}AccWorst"] = fmt(min(r["accuracy_mean"] for r in rows))
            macros[f"sort{tag}AccLowNoise"] = fmt(rows[0]["accuracy_mean"])
            macros[f"sort{tag}AccHighNoise"] = fmt(rows[-1]["accuracy_mean"])
            macros[f"sort{tag}PrecLowNoise"] = fmt(rows[0]["precision_mean"])
            macros[f"sort{tag}RecLowNoise"] = fmt(rows[0]["recall_mean"])
            macros[f"sort{tag}WellDetLowNoise"] = pct(rows[0]["well_detected_fraction"], 0)
            macros[f"sort{tag}WellDetHighNoise"] = pct(rows[-1]["well_detected_fraction"], 0)
            macros[f"sort{tag}TimeMedian"] = fmt(
                sorted(r["wall_seconds"] for r in rows)[len(rows) // 2], 1
            )
            macros[f"sort{tag}UnitsLowNoise"] = str(rows[0]["n_units_raw"])
            macros[f"sort{tag}CuratedLowNoise"] = str(rows[0]["n_units_curated"])
            macros[f"sort{tag}UnitsHighNoise"] = str(rows[-1]["n_units_raw"])
            macros[f"sort{tag}CuratedHighNoise"] = str(rows[-1]["n_units_curated"])
            # Per-noise-level entries, for the results table.
            for i, row in enumerate(rows):
                idx = "ABCDEFGH"[i]
                macros[f"sort{tag}Acc{idx}"] = fmt(row["accuracy_mean"])
                macros[f"sort{tag}WellDet{idx}"] = pct(row["well_detected_fraction"], 0)
                macros[f"sort{tag}Units{idx}"] = str(row["n_units_raw"])
                macros[f"sort{tag}Curated{idx}"] = str(row["n_units_curated"])
            for i, level in enumerate(sorted(exp3["noise_levels_uv"])):
                macros[f"sortNoise{'ABCDEFGH'[i]}"] = fmt(level, 1)

        # A ground-truth unit that scores zero in every run, at every noise
        # level and under both sorters, is not a sorter failure: it bounds the
        # accuracy any sorter can reach on this recording. Reporting accuracy
        # against an implied ceiling of 1.0 would overstate the gap.
        per_unit = [r.get("accuracy_per_unit") for r in runs]
        if all(isinstance(v, list) and v for v in per_unit):
            n_units_gt = len(per_unit[0])
            never = [
                i for i in range(n_units_gt)
                if all(run[i] == 0 for run in per_unit)
            ]
            macros["sortNeverDetected"] = str(len(never))
            macros["sortNeverDetectedIdx"] = (
                ", ".join(str(i) for i in never) or "none"
            )
            macros["sortCeiling"] = fmt(
                (n_units_gt - len(never)) / n_units_gt
            )

    # ---------------- experiment 4: DANDI ----------------------------------
    exp4 = load("exp4_dandi_access.json")
    if exp4:
        macros["dandiReachable"] = "yes" if exp4.get("any_reachable") else "no"
        macros["dandiCheckedAt"] = exp4["checked_at_utc"][:10]

    # ---------------- experiment 5: feature ablation ------------------------
    exp5 = load("exp5_feature_ablation.json")
    if exp5:
        base = exp5["conditions"]["baseline"]
        det = exp5["conditions"]["detrended"]
        macros["ablBudget"] = f"{int(exp5['budget']):,}".replace(",", "{,}")
        macros["ablNTest"] = str(exp5["n_test"])
        macros["ablNFeatBase"] = str(base["n_features"])
        macros["ablNFeatDet"] = str(det["n_features"])
        macros["ablSigmaShrinkBase"] = fmt(base["sigma_shrinkage"])
        macros["ablSigmaShrinkDet"] = fmt(det["sigma_shrinkage"])
        macros["ablSigmaErrBase"] = fmt(base["sigma_normalised_error"])
        macros["ablSigmaErrDet"] = fmt(det["sigma_normalised_error"])
        macros["ablErrOverallBase"] = fmt(base["normalised_error_median_overall"])
        macros["ablErrOverallDet"] = fmt(det["normalised_error_median_overall"])
        macros["ablMaxOtherChange"] = fmt(exp5["max_other_shrinkage_change"])
        macros["ablTrainSec"] = fmt(base["train_seconds"], 0)
        if base.get("flow_acceptance_rate") is not None:
            macros["ablAcceptRate"] = pct(base["flow_acceptance_rate"], 0)
        macros["ablDiagSec"] = fmt(base["diagnostic_seconds"], 0)

    macros["testCount"] = count_tests()

    # Any macro the manuscript references but no record supplied is defined as a
    # visible marker, so the paper still compiles and the gap is obvious on the
    # page rather than silently absent.
    paper = ROOT / "paper" / "paper.tex"
    if paper.exists():
        import re

        known = set(macros)
        used = set(re.findall(r"\\([a-zA-Z]+)\{\}", paper.read_text()))
        latex_builtins = {
            "maketitle", "columnwidth", "toprule", "midrule", "bottomrule",
            "centering", "ieeeclass", "pkg", "textbf", "today", "LaTeX",
        }
        for name in sorted(used - known - latex_builtins):
            if name.startswith(("hh", "cpg", "sort", "dandi", "abl", "test")):
                macros[name] = MISSING
                print(f"  undefined in records, marked ??: {name}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "% Generated by experiments/make_macros.py - do not edit by hand.",
        "% Every value is read from a JSON record in results/.",
        "",
    ]
    for key in sorted(macros):
        lines.append(f"\\newcommand{{\\{key}}}{{{macros[key]}}}")
    OUT.write_text("\n".join(lines) + "\n")
    print(f"wrote {OUT} with {len(macros)} macros")


if __name__ == "__main__":
    main()
