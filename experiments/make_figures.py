"""Regenerate every paper figure from the JSON records in ``results/``.

Figures are never drawn from numbers typed into a script: each one reads the
record written by the corresponding experiment, so a panel can always be traced
back to the run that produced it.

Palette: a validated categorical pair (blue / orange) for the two sorters, a
single-hue ordinal ramp for the ordered simulation budgets, and a blue-red
diverging map with a neutral grey midpoint for correlations.

Run:  python experiments/make_figures.py
"""

from __future__ import annotations

import json
import shutil
import warnings
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"

# --- palette (validated with the data-viz palette validator) ----------------
SERIES = {"spykingcircus2": "#257de0", "tridesclous2": "#f47230"}
ORDINAL = ("#84b9f3", "#257de0", "#0f4a96")      # light -> dark, one hue
INK = "#191919"
INK_SOFT = "#666666"
GRID = "#d8d8d8"
TRUTH = "#dc3c3d"
DIVERGING = LinearSegmentedColormap.from_list("blue_grey_red", ["#1757ac", "#efefef", "#dc3c3d"])

#: Printed width of a two-column float in the paper's layout, in inches, and of
#: a single column. Figures are drawn at the size they are printed: a 9.5 in
#: figure dropped into a 3.45 in column renders its 9 pt labels at under 4 pt.
FULL_WIDTH = 7.15
COL_WIDTH = 3.45

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "axes.edgecolor": INK_SOFT,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK_SOFT,
        "ytick.color": INK_SOFT,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.5,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)


def _clean(ax, spines=("top", "right")):
    for s in spines:
        ax.spines[s].set_visible(False)
    return ax


def _load(name: str) -> dict | None:
    path = RESULTS / name
    if not path.exists():
        print(f"  (skipped: {name} not found)")
        return None
    return json.loads(path.read_text())


# --------------------------------------------------------------------------- #
def figure_1_model_behaviour() -> None:
    """Reference voltage traces for both models."""
    from neuroinfer.models.cpg import CPGConfig, CPGSimulator
    from neuroinfer.models.hodgkin_huxley import HHSimulator

    hh = HHSimulator(seed=20261213)
    trace = hh.run(np.array([[50.0, 5.0, 0.1, 0.07, 1000.0, -60.0, 0.01, -70.0]]))
    config = CPGConfig()
    cpg = CPGSimulator(config=config, seed=20261213)
    rhythm = cpg.run(np.array([[60.0, 10.0, 0.1, 0.6, 0.2, 2.0, 50.0]]))

    fig, axes = plt.subplots(2, 1, figsize=(COL_WIDTH, 3.5))
    axes[0].plot(hh.config.time, trace[0], lw=0.7, color=ORDINAL[1])
    axes[0].set_ylabel("V (mV)")
    axes[0].set_xlabel("time (ms)")
    axes[0].set_title("a  Hodgkin–Huxley neuron, step-current response", loc="left")
    axes[0].grid(axis="x", visible=False)

    t = np.arange(rhythm.shape[2]) * config.dt_stored
    axes[1].plot(t, rhythm[0, 0], lw=0.5, color=ORDINAL[1])
    axes[1].plot(t, rhythm[0, 1] - 140, lw=0.5, color=SERIES["tridesclous2"])
    axes[1].set_xlim(0, t[-1] * 1.10)
    axes[1].text(t[-1] * 1.02, -65, "cell 1", ha="left", va="center",
                 fontsize=8, color=ORDINAL[2])
    axes[1].text(t[-1] * 1.02, -205, "cell 2", ha="left", va="center",
                 fontsize=8, color=SERIES["tridesclous2"])
    axes[1].set_ylabel("V (mV, offset)")
    axes[1].set_xlabel("time (ms)")
    axes[1].set_title("b  Half-centre CPG, alternating bursts", loc="left")
    axes[1].set_yticks([])
    axes[1].grid(axis="x", visible=False)
    for ax in axes:
        _clean(ax)
    axes[1].spines["left"].set_visible(False)

    fig.tight_layout()
    fig.savefig(FIGURES / "fig1_model_behaviour.pdf")
    fig.savefig(FIGURES / "fig1_model_behaviour.png")
    plt.close(fig)
    print("  fig1_model_behaviour")


def figure_2_hh_posterior() -> None:
    """Posterior marginals for the reference Hodgkin-Huxley observation."""
    record = _load("exp1_hh_npe.json")
    samples_path = RESULTS / "exp1_reference_posterior_samples.npy"
    if record is None or not samples_path.exists():
        return
    samples = np.load(samples_path)
    # The samples are written for the largest budget only; take the label from
    # the record rather than typing it, so the figure cannot drift from the run.
    budget_label = f"{int(max(record['budgets'], key=int)):,}".replace(",", " ")
    names = record["parameter_names"]
    bounds = record["prior_bounds"]
    truth = record["reference_theta"]

    fig, axes = plt.subplots(2, 4, figsize=(FULL_WIDTH, 3.3))
    for j, (ax, name) in enumerate(zip(axes.ravel(), names)):
        low, high = bounds[name]
        ax.hist(samples[:, j], bins=40, range=(low, high),
                color=ORDINAL[1], alpha=0.9, edgecolor="none")
        ax.axvline(truth[j], color=TRUTH, lw=1.6)
        ax.set_title(name, fontsize=9)
        ax.set_yticks([])
        ax.set_xlim(low, high)
        ax.grid(visible=False)
        _clean(ax, ("top", "right", "left"))
    axes[0, 0].text(0.04, 0.88, "red: true value", transform=axes[0, 0].transAxes,
                    fontsize=7.5, color=TRUTH)
    fig.suptitle(
        f"Posterior marginals, {budget_label}-simulation budget", fontsize=10, y=1.01
    )
    fig.tight_layout()
    fig.savefig(FIGURES / "fig2_hh_posterior.pdf")
    fig.savefig(FIGURES / "fig2_hh_posterior.png")
    plt.close(fig)
    print("  fig2_hh_posterior")


def figure_3_budget_and_calibration() -> None:
    """Accuracy and calibration as a function of simulation budget."""
    record = _load("exp1_hh_npe.json")
    if record is None:
        return
    budgets = sorted(record["budgets"], key=int)

    fig, axes = plt.subplots(1, 2, figsize=(FULL_WIDTH, 2.9))

    errors = [record["budgets"][b]["normalised_error_median_overall"] for b in budgets]
    axes[0].plot([int(b) for b in budgets], errors, "-o", lw=2, ms=7,
                 color=ORDINAL[2], zorder=3)
    axes[0].axhline(0.25, ls="--", lw=1, color=INK_SOFT)
    axes[0].text(int(budgets[0]), 0.25 + 0.006, "uninformative posterior (0.25)",
                 fontsize=7.5, color=INK_SOFT, va="bottom")
    for i, (b, e) in enumerate(zip(budgets, errors)):
        # First and last points sit on the axis edges, so their labels are
        # pushed inward rather than centred, where they would be clipped.
        align = "left" if i == 0 else ("right" if i == len(budgets) - 1 else "center")
        dx = 6 if i == 0 else (-6 if i == len(budgets) - 1 else 0)
        axes[0].annotate(f"{e:.3f}", (int(b), e), textcoords="offset points",
                         xytext=(dx, -13), ha=align, fontsize=7.5, color=INK)
    axes[0].set_xscale("log")
    axes[0].set_xlabel("simulation budget")
    axes[0].set_ylabel("median normalised error")
    axes[0].set_title("a  Point-estimate accuracy", loc="left")
    axes[0].set_ylim(0, 0.30)
    _clean(axes[0])

    for colour, b in zip(ORDINAL, budgets):
        levels = record["budgets"][b]["coverage_levels"]
        pooled = record["budgets"][b]["coverage_pooled"]
        axes[1].plot(levels, pooled, "-o", lw=2, ms=6, color=colour, label=f"{int(b):,}", zorder=3)
    axes[1].plot([0.4, 1.0], [0.4, 1.0], ls="--", lw=1, color=INK_SOFT, zorder=1)
    # Label the diagonal below it, where the coverage curves do not run: the
    # curves sit just under the diagonal, so a label above it lands on the data.
    axes[1].text(0.78, 0.63, "perfect calibration", fontsize=7.5, color=INK_SOFT,
                 ha="left", va="center", rotation=38,
                 rotation_mode="anchor")
    axes[1].set_xlabel("nominal credible level")
    axes[1].set_ylabel("empirical coverage")
    axes[1].set_title("b  Calibration", loc="left")
    axes[1].legend(title="budget", fontsize=8, title_fontsize=8, loc="lower right")
    _clean(axes[1])

    fig.tight_layout()
    fig.savefig(FIGURES / "fig3_budget_calibration.pdf")
    fig.savefig(FIGURES / "fig3_budget_calibration.png")
    plt.close(fig)
    print("  fig3_budget_calibration")


def figure_4_sbc_ranks() -> None:
    """Simulation-based calibration rank histograms at the largest budget."""
    record = _load("exp1_hh_npe.json")
    if record is None:
        return
    budget = max(record["budgets"], key=int)
    path = RESULTS / f"exp1_sbc_ranks_{budget}.npy"
    if not path.exists():
        print(f"  (skipped: {path.name} not found)")
        return
    ranks = np.load(path)
    names = record["parameter_names"]
    n_bins = 10
    n_test = ranks.shape[0]
    expected = n_test / n_bins
    band = 2.0 * np.sqrt(expected * (1 - 1 / n_bins))

    # A panel grid is only comparable on a shared scale: with per-panel limits
    # the uniformity band sits at a different height in each one and a reader
    # cannot see which histogram departs further from flat.
    counts = np.stack([
        np.histogram(ranks[:, j], bins=n_bins, range=(0, ranks.max() + 1))[0]
        for j in range(len(names))
    ])
    y_top = float(max(counts.max(), expected + band)) * 1.12

    fig, axes = plt.subplots(2, 4, figsize=(FULL_WIDTH, 3.3), sharey=True)
    for j, (ax, name) in enumerate(zip(axes.ravel(), names)):
        ax.hist(ranks[:, j], bins=n_bins, range=(0, ranks.max() + 1),
                color=ORDINAL[1], alpha=0.9, edgecolor="none")
        ax.axhspan(expected - band, expected + band, color=GRID, alpha=0.7, zorder=0)
        ax.axhline(expected, color=INK_SOFT, lw=0.8, ls="--")
        ax.set_title(name, fontsize=9)
        ax.set_xticks([])
        ax.set_ylim(0, y_top)
        if j >= 4:
            ax.set_xlabel("rank", fontsize=8)
        if j % 4 == 0:
            ax.set_ylabel("count", fontsize=8)
        ax.grid(visible=False)
        _clean(ax, ("top", "right"))
    fig.suptitle(
        "SBC rank histograms (grey band: 95% interval under uniformity)",
        fontsize=10, y=1.01,
    )
    fig.tight_layout()
    fig.savefig(FIGURES / "fig4_sbc_ranks.pdf")
    fig.savefig(FIGURES / "fig4_sbc_ranks.png")
    plt.close(fig)
    print("  fig4_sbc_ranks")


def figure_5_cpg_degeneracy() -> None:
    """Which CPG conductances the rhythm constrains, and how they compensate."""
    record = _load("exp2_cpg_npe.json")
    if record is None:
        return
    names = record["parameter_names"]
    widths = np.array(record["reference_posterior_relative_width"])
    order = np.argsort(widths)

    samples_path = RESULTS / "exp2_reference_posterior_samples.npy"
    corr = (
        np.corrcoef(np.load(samples_path), rowvar=False)
        if samples_path.exists() else None
    )

    fig, axes = plt.subplots(1, 2, figsize=(FULL_WIDTH, 3.0),
                             gridspec_kw={"width_ratios": [1.15, 1]})

    ax = axes[0]
    ypos = np.arange(len(names))
    ax.barh(ypos, widths[order], color=ORDINAL[1], height=0.62)
    ax.axvline(1.0, ls="--", lw=1, color=INK_SOFT)
    # Right-aligned at the line, so the label grows inward instead of off-panel.
    ax.text(0.98, len(names) - 0.35, "prior width", fontsize=7.5, color=INK_SOFT,
            va="top", ha="right")
    for y, value in zip(ypos, widths[order]):
        ax.annotate(f"{value:.2f}", (value, y), textcoords="offset points",
                    xytext=(4, 0), va="center", fontsize=7.5, color=INK)
    ax.set_yticks(ypos)
    ax.set_yticklabels([names[j] for j in order])
    ax.set_xlabel("posterior width / prior width")
    ax.set_title("a  Constraint from the rhythm", loc="left")
    # Leave room to the right of the widest bar for its value label.
    ax.set_xlim(0, max(1.30, float(widths.max()) * 1.28))
    ax.grid(axis="y", visible=False)
    _clean(ax)

    ax = axes[1]
    if corr is not None:
        # Mask the diagonal: a correlation of 1 with itself is not a finding, and
        # at full saturation it dominates the off-diagonal structure that is.
        display = corr.copy()
        np.fill_diagonal(display, np.nan)
        cmap = DIVERGING.copy()
        cmap.set_bad(color="#f4f4f4")
        im = ax.imshow(display, cmap=cmap, vmin=-1, vmax=1)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names, fontsize=8)
        for i in range(len(names)):
            for j in range(len(names)):
                if i != j and abs(corr[i, j]) > 0.4:
                    ax.text(j, i, f"{corr[i, j]:+.2f}", ha="center", va="center",
                            fontsize=6.5, color=INK)
        cb = fig.colorbar(im, ax=ax, shrink=0.82)
        cb.set_label("posterior correlation", fontsize=8)
        cb.outline.set_visible(False)
    ax.set_title("b  Compensation structure", loc="left")
    ax.grid(visible=False)

    fig.tight_layout()
    fig.savefig(FIGURES / "fig5_cpg_degeneracy.pdf")
    fig.savefig(FIGURES / "fig5_cpg_degeneracy.png")
    plt.close(fig)
    print("  fig5_cpg_degeneracy")


def figure_6_sorting_benchmark() -> None:
    """Sorting accuracy, unit yield and runtime against recording noise."""
    record = _load("exp3_sorting_benchmark.json")
    if record is None:
        return
    runs = [r for r in record["runs"] if r.get("error") is None]
    if not runs:
        print("  (skipped: every sorting run failed)")
        return
    sorters = [s for s in record["sorters"] if any(r["sorter"] == s for r in runs)]

    # Panel b often has two exactly coincident series (both sorters recover the
    # same ground-truth units). Drawing the second dashed with open markers keeps
    # the coincidence visible instead of hiding one line beneath the other.
    styles = {sorters[0]: {"ls": "-", "mfc": None}}
    if len(sorters) > 1:
        styles[sorters[1]] = {"ls": "--", "mfc": "white"}

    fig, axes = plt.subplots(1, 3, figsize=(FULL_WIDTH, 2.6))
    for sorter in sorters:
        rows = sorted((r for r in runs if r["sorter"] == sorter),
                      key=lambda r: r["noise_level_uv"])
        noise = [r["noise_level_uv"] for r in rows]
        colour = SERIES.get(sorter, ORDINAL[1])

        axes[0].plot(noise, [r["accuracy_mean"] for r in rows], "-o",
                     lw=2, ms=6, color=colour, label=sorter, zorder=3)
        style = styles.get(sorter, {})
        axes[1].plot(noise, [r["well_detected_fraction"] for r in rows], "o",
                     ls=style.get("ls", "-"), lw=2, ms=7, color=colour,
                     markerfacecolor=style.get("mfc") or colour,
                     markeredgecolor=colour, markeredgewidth=1.6,
                     label=sorter, zorder=3)
        axes[2].plot(noise, [r["wall_seconds"] for r in rows], "-o",
                     lw=2, ms=6, color=colour, label=sorter, zorder=3)
        # Direct labels: the orange slot sits below 3:1 on white, so identity
        # never rests on colour alone.
        axes[0].annotate(sorter, (noise[-1], rows[-1]["accuracy_mean"]),
                         textcoords="offset points", xytext=(-4, -14),
                         ha="right", fontsize=7.5, color=colour)

    axes[0].set_ylabel("mean accuracy")
    axes[0].set_title("a  Accuracy vs ground truth", loc="left")
    axes[0].set_ylim(0, 1.0)
    axes[1].set_ylabel("well-detected fraction")
    axes[1].set_title("b  Units recovered", loc="left")
    axes[1].set_ylim(0, 1.05)
    # State the coincidence explicitly when the two series agree everywhere.
    if len(sorters) == 2:
        series = [
            [r["well_detected_fraction"]
             for r in sorted((q for q in runs if q["sorter"] == s),
                             key=lambda q: q["noise_level_uv"])]
            for s in sorters
        ]
        if series[0] == series[1]:
            axes[1].text(0.97, 0.30, "series coincide: both sorters\n"
                         "recover the same units",
                         transform=axes[1].transAxes, ha="right", va="top",
                         fontsize=7.5, color=INK_SOFT)
    axes[1].legend(fontsize=8, loc="lower left", handlelength=2.4)
    axes[2].set_ylabel("wall-clock seconds")
    axes[2].set_title("c  Runtime", loc="left")
    for ax in axes:
        ax.set_xlabel("noise level (µV)")
        _clean(ax)


    fig.tight_layout()
    fig.savefig(FIGURES / "fig6_sorting_benchmark.pdf")
    fig.savefig(FIGURES / "fig6_sorting_benchmark.png")
    plt.close(fig)
    print("  fig6_sorting_benchmark")


def figure_7_feature_ablation() -> None:
    """What the attempted repair did to each parameter, and what it did not."""
    record = _load("exp5_feature_ablation.json")
    if record is None:
        return
    names = record["parameter_names"]
    base = np.array(record["conditions"]["baseline"]["shrinkage_median_per_parameter"])
    det = np.array(record["conditions"]["detrended"]["shrinkage_median_per_parameter"])
    delta = det - base
    sigma_i = record["sigma_index"]

    fig, axes = plt.subplots(1, 2, figsize=(FULL_WIDTH, 3.0),
                             gridspec_kw={"width_ratios": [1.3, 1]})

    # ---- (a) shrinkage under both feature sets ----------------------------
    ax = axes[0]
    x = np.arange(len(names))
    width = 0.38
    ax.bar(x - width / 2 - 0.012, base, width, label="7 statistics (shipped)",
           color="#257de0")
    ax.bar(x + width / 2 + 0.012, det, width, label="+ detrended rest SD",
           color="#f47230")
    ax.axhline(0.0, lw=0.8, color=INK_SOFT)

    # The target parameter's detrended value is slightly negative, so the axis
    # has to admit negatives or the bar that matters most would be invisible.
    lo = min(0.0, float(min(base.min(), det.min()))) - 0.06
    ax.set_ylim(lo, 1.0)
    for xi, value in ((x[sigma_i] - width / 2 - 0.012, base[sigma_i]),
                      (x[sigma_i] + width / 2 + 0.012, det[sigma_i])):
        ax.annotate(f"{value:+.3f}", (xi, value), textcoords="offset points",
                    xytext=(0, 4 if value >= 0 else -11), ha="center",
                    fontsize=7.5, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("posterior shrinkage")
    ax.set_title("a  Shrinkage under each feature set", loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=1)
    ax.grid(axis="x", visible=False)
    _clean(ax)

    # ---- (b) the change, which is the actual result -----------------------
    ax = axes[1]
    colours = [TRUTH if i == sigma_i else "#257de0" for i in range(len(names))]
    ax.barh(x, delta, color=colours, height=0.62)
    ax.axvline(0.0, lw=0.8, color=INK_SOFT)
    ax.set_yticks(x)
    ax.set_yticklabels(names, fontsize=8)
    ax.invert_yaxis()
    biggest = int(np.argmax(np.abs(delta)))
    for i in (sigma_i, biggest):
        ax.annotate(f"{delta[i]:+.3f}", (delta[i], x[i]), textcoords="offset points",
                    xytext=(6 if delta[i] >= 0 else -6, 0),
                    ha="left" if delta[i] >= 0 else "right",
                    va="center", fontsize=7.5, color=INK)
    span = float(np.abs(delta).max()) * 1.6
    ax.set_xlim(-span, span)
    ax.set_xlabel("change in shrinkage")
    ax.set_title("b  Effect of adding the statistic", loc="left")
    ax.text(0.98, 0.04, f"target: {names[sigma_i]}", transform=ax.transAxes,
            ha="right", fontsize=7.5, color=TRUTH)
    ax.grid(axis="y", visible=False)
    _clean(ax)

    fig.tight_layout()
    fig.savefig(FIGURES / "fig7_feature_ablation.pdf")
    fig.savefig(FIGURES / "fig7_feature_ablation.png")
    plt.close(fig)
    print("  fig7_feature_ablation")


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    print("rendering figures ...")
    figure_1_model_behaviour()
    figure_2_hh_posterior()
    figure_3_budget_and_calibration()
    figure_4_sbc_ranks()
    figure_5_cpg_degeneracy()
    figure_6_sorting_benchmark()
    figure_7_feature_ablation()
    # The paper keeps its own copy so the LaTeX source is self-contained for
    # submission, and \graphicspath searches that copy first. Syncing it here
    # rather than by hand removes the failure where the paper silently compiles
    # against figures from an earlier run.
    paper_figures = FIGURES.parents[1] / "paper" / "figures"
    if paper_figures.parent.exists():
        paper_figures.mkdir(exist_ok=True)
        copied = 0
        for pdf in sorted(FIGURES.glob("*.pdf")):
            shutil.copy2(pdf, paper_figures / pdf.name)
            copied += 1
        print(f"synced {copied} figures to {paper_figures}")

    print(f"figures in {FIGURES}")


if __name__ == "__main__":
    main()
