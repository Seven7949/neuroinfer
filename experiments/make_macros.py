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
