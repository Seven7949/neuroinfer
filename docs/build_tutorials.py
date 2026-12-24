"""Build (and optionally execute) the tutorial notebooks.

Notebooks are defined here as plain Python so they stay reviewable in a diff;
``python docs/build_tutorials.py --execute`` regenerates them with outputs, which
is how the shipped notebooks are produced.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import nbformat as nbf

TUTORIALS = Path(__file__).resolve().parent / "tutorials"


def notebook(cells: list[tuple[str, str]]) -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.cells = [
        nbf.v4.new_markdown_cell(src) if kind == "md" else nbf.v4.new_code_cell(src)
        for kind, src in cells
    ]
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    }
    return nb


TUTORIAL_01 = [
    ("md", """# 1. Inferring Hodgkin-Huxley parameters from a voltage trace

This tutorial recovers the conductances of a single-compartment Hodgkin-Huxley
neuron from one step-current response, using neural posterior estimation.

The workflow is the same for any simulator:

1. define a prior over parameters,
2. simulate parameter-data pairs,
3. reduce each trace to summary statistics,
4. train a density estimator,
5. **check the posterior before believing it.**

Step 5 is the one most often skipped. A posterior that has not been calibrated
is a hypothesis, not a result."""),
    ("code", """import warnings
warnings.filterwarnings("ignore")

import matplotlib.pyplot as plt
import numpy as np
import torch

from neuroinfer.models.hodgkin_huxley import HHSimulator, PARAM_NAMES, PRIOR_BOUNDS
from neuroinfer.features import hh_summary_stats, HH_FEATURE_NAMES
from neuroinfer.inference import build_box_prior, simulate_for_sbi, train_npe, evaluate_posterior

torch.manual_seed(0)
np.random.seed(0)
print("parameters:", PARAM_NAMES)"""),
    ("md", """## The forward model

The simulator is vectorised over the parameter batch, which is what makes a
budget of several thousand simulations practical. Here is the response of one
reference neuron."""),
    ("code", """simulator = HHSimulator(seed=0)
theta_true = np.array([[50.0, 5.0, 0.1, 0.07, 1000.0, -60.0, 0.01, -70.0]])
trace = simulator.run(theta_true)

t = simulator.config.time
fig, ax = plt.subplots(figsize=(8, 3))
ax.plot(t, trace[0], lw=0.8, color="#1b3a6b")
ax.set_xlabel("time (ms)"); ax.set_ylabel("V (mV)")
ax.set_title("Reference Hodgkin-Huxley response")
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.show()

x_observed = torch.as_tensor(hh_summary_stats(trace), dtype=torch.float32)[0]
for name, value in zip(HH_FEATURE_NAMES, x_observed.numpy()):
    print(f"{name:>16}: {value: .3f}")"""),
    ("md", """## Simulating the training set

`simulate_for_sbi` runs the simulator in chunks and keeps only the summary
statistics, so memory stays flat as the budget grows. Non-finite rows are
dropped before they can poison training."""),
    ("code", """prior = build_box_prior(PRIOR_BOUNDS, PARAM_NAMES)
theta, x, budget = simulate_for_sbi(
    prior.sample((2000,)), simulator.run, hh_summary_stats, chunk_size=500, verbose=False
)
print(f"{budget.n_valid}/{budget.n_simulations} valid simulations "
      f"at {budget.simulations_per_second:.0f} sims/s")"""),
    ("md", "## Training the posterior\n\nA neural spline flow handles the bounded, correlated posteriors typical of\nconductance-based models better than a simpler density estimator."),
    ("code", """posterior, summary = train_npe(prior, theta, x, seed=0)
print("best validation log prob:", summary["best_validation_loss"][-1])"""),
    ("md", "## The posterior for the observed trace"),
    ("code", """samples = posterior.sample((5000,), x=x_observed, show_progress_bars=False).numpy()

fig, axes = plt.subplots(2, 4, figsize=(13, 5))
for j, (ax, name) in enumerate(zip(axes.ravel(), PARAM_NAMES)):
    low, high = PRIOR_BOUNDS[name]
    ax.hist(samples[:, j], bins=40, range=(low, high), color="#4878a8", alpha=0.85)
    ax.axvline(theta_true[0, j], color="#c0392b", lw=2, label="truth")
    ax.set_title(name, fontsize=10); ax.set_yticks([])
    ax.spines[["top", "right", "left"]].set_visible(False)
axes[0, 0].legend(fontsize=8)
fig.suptitle("Posterior marginals (red = ground truth)")
plt.tight_layout(); plt.show()"""),
    ("md", """Some marginals are sharply peaked at the truth; others span most of the prior.
That is the expected result, not a failure: a single step response does not
constrain every conductance. The next cell quantifies it."""),
    ("code", """widths = np.array([PRIOR_BOUNDS[n][1] - PRIOR_BOUNDS[n][0] for n in PARAM_NAMES])
relative_width = samples.std(axis=0) / (widths / np.sqrt(12.0))
for name, rel in zip(PARAM_NAMES, relative_width):
    bar = "#" * round(rel * 30)
    print(f"{name:>10}  {rel:4.2f}  {bar}")
print("\\n(1.00 = as wide as the prior, i.e. the data say nothing about it)")"""),
    ("md", """## Checking calibration

Held-out test cases let us ask whether the posterior's stated uncertainty is
honest: of the cases whose truth should fall in the 90% credible interval, 90%
should actually do so."""),
    ("code", """theta_test, x_test, _ = simulate_for_sbi(
    prior.sample((100,)), simulator.run, hh_summary_stats, chunk_size=100, verbose=False
)
evaluation = evaluate_posterior(
    posterior, theta_test, x_test, PRIOR_BOUNDS, PARAM_NAMES, n_posterior_samples=500
)
for level, cov in zip(evaluation["coverage"]["credible_levels"],
                      evaluation["coverage"]["coverage_pooled"]):
    print(f"nominal {level:.2f} -> empirical {cov:.3f}")
print(f"\\nmedian normalised error: {evaluation['normalised_error']['median_overall']:.3f} "
      f"(uninformative posterior = 0.25)")"""),
    ("md", """Empirical coverage below the nominal level means the posterior is
over-confident; above means it is conservative. With a modest budget expect
mild over-confidence - increasing the budget is the usual remedy, and
`experiments/exp1_hh_npe.py` measures exactly that trade-off.

**Next:** tutorial 2 applies the same workflow to a rhythm-generating circuit,
where parameter degeneracy dominates."""),
]

TUTORIAL_02 = [
    ("md", """# 2. A central pattern generator and the limits of identifiability

A half-centre oscillator - two neurons coupled by reciprocal inhibition -
produces an alternating rhythm that neither cell generates alone. Many
different conductance sets produce nearly the same rhythm, a property known as
degeneracy (Prinz et al., 2004).

This tutorial asks a question that a point estimate cannot answer: *which*
conductances does an observed rhythm actually pin down?"""),
    ("code", """import warnings
warnings.filterwarnings("ignore")

import matplotlib.pyplot as plt
import numpy as np
import torch

from neuroinfer.models.cpg import CPGSimulator, CPGConfig, PARAM_NAMES, PRIOR_BOUNDS
from neuroinfer.features import cpg_summary_stats, CPG_FEATURE_NAMES
from neuroinfer.inference import build_box_prior, simulate_for_sbi, train_npe

torch.manual_seed(0); np.random.seed(0)
config = CPGConfig()
simulator = CPGSimulator(config=config, seed=0)
summarise = lambda traces: cpg_summary_stats(traces, dt=config.dt_stored)
print("parameters:", PARAM_NAMES)"""),
    ("md", "## The reference rhythm"),
    ("code", """theta_true = np.array([[60.0, 10.0, 0.1, 0.6, 0.2, 2.0, 50.0]])
traces = simulator.run(theta_true)
t = np.arange(traces.shape[2]) * config.dt_stored

fig, ax = plt.subplots(figsize=(10, 3))
ax.plot(t, traces[0, 0], lw=0.7, color="#1b3a6b", label="cell 1")
ax.plot(t, traces[0, 1] - 130, lw=0.7, color="#b5651d", label="cell 2")
ax.set_xlabel("time (ms)"); ax.set_ylabel("V (mV, offset)")
ax.set_title("Alternating bursts in a half-centre oscillator")
ax.legend(loc="upper right", fontsize=8)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.show()

x_observed = torch.as_tensor(summarise(traces), dtype=torch.float32)[0]
for name, value in zip(CPG_FEATURE_NAMES, x_observed.numpy()):
    print(f"{name:>18}: {value: .3f}")"""),
    ("md", """A phase lag near 0.5 is the signature of antiphase bursting: the two cells
alternate, each firing halfway through the other's cycle.

## How much of conductance space is rhythmic?

Before inference, it is worth asking how special the rhythmic regime is."""),
    ("code", """prior = build_box_prior(PRIOR_BOUNDS, PARAM_NAMES)
theta, x, budget = simulate_for_sbi(
    prior.sample((1500,)), simulator.run, summarise, chunk_size=250, verbose=False
)
features = x.numpy()
bursting = (features[:, 0] > 0) & (features[:, 3] >= 3) & (features[:, 7] > 0.3)
print(f"{budget.n_valid} simulations at {budget.simulations_per_second:.1f} sims/s")
print(f"alternating bursters: {bursting.mean():.1%}")
print(f"any measurable rhythm: {(features[:, 0] > 0).mean():.1%}")"""),
    ("md", """Most of the prior volume is silent, tonic or winner-take-all. The rhythm is a
thin region of parameter space, which is precisely why inferring it from the
rhythm alone is interesting.

## Training and reading the posterior"""),
    ("code", """posterior, summary = train_npe(prior, theta, x, seed=0)
samples = posterior.sample((5000,), x=x_observed, show_progress_bars=False).numpy()

widths = np.array([PRIOR_BOUNDS[n][1] - PRIOR_BOUNDS[n][0] for n in PARAM_NAMES])
relative_width = samples.std(axis=0) / (widths / np.sqrt(12.0))
order = np.argsort(relative_width)
print("constrained by the rhythm (narrow posterior) -> unconstrained:\\n")
for j in order:
    bar = "#" * round(relative_width[j] * 30)
    print(f"{PARAM_NAMES[j]:>10}  {relative_width[j]:4.2f}  {bar}")"""),
    ("md", """## Compensation between parameters

Degeneracy shows up as correlation: if two conductances can trade off against
each other while leaving the rhythm unchanged, the posterior is diagonal rather
than axis-aligned."""),
    ("code", """corr = np.corrcoef(samples, rowvar=False)
fig, ax = plt.subplots(figsize=(5.5, 4.6))
im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(PARAM_NAMES))); ax.set_xticklabels(PARAM_NAMES, rotation=45, ha="right")
ax.set_yticks(range(len(PARAM_NAMES))); ax.set_yticklabels(PARAM_NAMES)
ax.set_title("Posterior correlation structure")
plt.colorbar(im, ax=ax, shrink=0.8); plt.tight_layout(); plt.show()

iu = np.triu_indices(len(PARAM_NAMES), k=1)
strongest = sorted(zip(corr[iu], zip(*iu)), key=lambda p: -abs(p[0]))[:3]
for value, (i, j) in strongest:
    print(f"{PARAM_NAMES[i]:>10} vs {PARAM_NAMES[j]:<10} r = {value:+.3f}")"""),
    ("md", """A strong off-diagonal entry is a compensation mechanism the posterior has
found: changing one conductance can be offset by changing its partner. Reporting
a single best-fit parameter set would hide exactly this structure.

**Next:** tutorial 3 moves from models to recordings."""),
]

TUTORIAL_03 = [
    ("md", """# 3. Spike sorting, from DANDI or from ground truth

This tutorial runs the sorting pipeline end to end and scores it. Two data
sources are shown:

* a **synthetic ground-truth recording**, where every spike's origin is known,
  so true accuracy can be measured;
* an **NWB file from the DANDI Archive**, which is what you use on real data.

Accuracy can only be measured in the first case. On archive data the honest
statement is about unit yield and quality metrics, not accuracy."""),
    ("code", """import warnings
warnings.filterwarnings("ignore")

import matplotlib.pyplot as plt
import numpy as np

from neuroinfer.sorting import (
    SyntheticConfig, make_ground_truth_recording, SortingPipeline,
    PreprocessConfig, CurationConfig, compare_to_ground_truth,
    summarise_quality_metrics, describe_recording,
)

recording, ground_truth = make_ground_truth_recording(
    SyntheticConfig(duration_s=30.0, num_channels=16, num_units=8, noise_level=5.0, seed=0)
)
print(describe_recording(recording))
print("ground-truth units:", len(ground_truth.unit_ids))"""),
    ("md", "## What the probe sees"),
    ("code", """traces = recording.get_traces(start_frame=0, end_frame=15000)
fig, ax = plt.subplots(figsize=(10, 4))
for ch in range(6):
    ax.plot(np.arange(traces.shape[0]) / 30.0, traces[:, ch] + ch * 120,
            lw=0.4, color="#1b3a6b")
ax.set_xlabel("time (ms)"); ax.set_ylabel("channel (offset)")
ax.set_title("Raw extracellular traces, first six channels")
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.show()"""),
    ("md", """## Running the pipeline

Four explicit stages: band-pass filter and common-median reference, sort,
compute quality metrics, then curate against stated thresholds. Each stage's
wall time is recorded."""),
    ("code", """pipeline = SortingPipeline(
    output_dir="runs/tutorial03",
    sorter_name="spykingcircus2",
    preprocess=PreprocessConfig(freq_min=300.0, freq_max=6000.0),
    curation=CurationConfig(min_snr=4.0, max_isi_violations_ratio=0.1),
)
run = pipeline.run(recording)
print("error:", run.error)
print(f"units: {run.n_units_raw} sorted -> {run.n_units_curated} after curation")
for stage, seconds in run.timings.items():
    print(f"  {stage:>14}: {seconds:6.1f} s")"""),
    ("md", "## Scoring against ground truth"),
    ("code", """scored = compare_to_ground_truth(ground_truth, pipeline.sorting)
print(f"mean accuracy  {scored['accuracy_mean']:.3f}")
print(f"mean precision {scored['precision_mean']:.3f}")
print(f"mean recall    {scored['recall_mean']:.3f}")
print(f"well detected  {scored['categories'].get('num_well_detected', 0)}"
      f"/{scored['n_ground_truth_units']}")
print("categories:", scored["categories"])

performance = scored["performance_by_unit"]
fig, ax = plt.subplots(figsize=(7, 3))
ax.bar(range(len(performance)), performance["accuracy"].to_numpy(), color="#4878a8")
ax.axhline(0.8, ls="--", color="#c0392b", lw=1, label="well-detected threshold")
ax.set_xlabel("ground-truth unit"); ax.set_ylabel("accuracy"); ax.set_ylim(0, 1)
ax.legend(fontsize=8); ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.show()"""),
    ("md", """`num_redundant` and `num_false_positive` matter as much as accuracy: a sorter
that splits one neuron across three clusters can look productive while being
wrong. This is why the pipeline reports unit categories rather than a unit count
alone.

## Quality metrics and curation"""),
    ("code", """metrics = pipeline.quality_metrics
print(metrics.round(3).to_string())
print()
for name, stats in summarise_quality_metrics(metrics).items():
    if isinstance(stats, dict) and stats.get("median") is not None:
        print(f"{name:>22}: median {stats['median']:.3f}  IQR {np.round(stats['iqr'], 3)}")"""),
    ("md", """## Reading from the DANDI Archive

On real data the only change is where the recording comes from. The cell below
is written to degrade gracefully: if the archive is unreachable - as it is in a
sandboxed environment without network access - it reports that rather than
failing silently.

> **Note on the output below.** The `dandi` client writes its own connection
> diagnostics, including a traceback, straight to stderr before raising. Those
> lines are the client talking, not a failure of this tutorial. What matters is
> the last block: our loader converts whatever went wrong into a typed
> `DandiAccessError`, which the cell catches and explains. On a machine with
> network access none of it appears and the asset list prints instead."""),
    ("code", """import logging

from neuroinfer.sorting import DandiAccessError, list_dandiset_assets

# The dandi client logs its own connection failures before raising. We convert
# those into a typed DandiAccessError, so silence the duplicate noise and let
# the handled path speak for itself.
for name in ("dandi", "urllib3", "requests"):
    logging.getLogger(name).setLevel(logging.CRITICAL)

try:
    assets = list_dandiset_assets("000409", limit=3)
    for asset in assets:
        print(f"{asset['path']}  ({asset['size'] / 1e9:.2f} GB)")
except DandiAccessError as exc:
    print("DANDI Archive not reachable from this environment:")
    print(" ", str(exc)[:200])
    print("\\nWith network access, the next step would be:")
    print("  recording = load_dandi_recording('000409', assets[0]['path'], stream=True)")
    print("  run = SortingPipeline(output_dir='runs/dandi', "
          "sorter_name='spykingcircus2').run(recording)")"""),
    ("md", """Everything downstream of `load_dandi_recording` is identical to the synthetic
case, because both return a SpikeInterface recording object. The one thing that
changes is what you may claim: without ground truth there is no accuracy, only
yield and quality metrics."""),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true", help="run the notebooks")
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--only", help="substring of the notebook filename to build")
    args = parser.parse_args()

    TUTORIALS.mkdir(parents=True, exist_ok=True)
    built = {
        "01_hodgkin_huxley_inference.ipynb": TUTORIAL_01,
        "02_cpg_degeneracy.ipynb": TUTORIAL_02,
        "03_spike_sorting.ipynb": TUTORIAL_03,
    }

    for filename, cells in built.items():
        if args.only and args.only not in filename:
            continue
        nb = notebook(cells)
        path = TUTORIALS / filename
        if args.execute:
            from nbclient import NotebookClient

            print(f"executing {filename} ...", flush=True)
            client = NotebookClient(
                nb, timeout=args.timeout, kernel_name="python3",
                resources={"metadata": {"path": str(TUTORIALS)}},
            )
            client.execute()
        nbf.write(nb, path)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
