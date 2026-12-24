# neuroinfer

Simulation-based inference for mechanistic neuron models, and a reproducible
spike-sorting pipeline for DANDI datasets — in one documented library with
runnable tutorials.

Two things computational neuroscientists do repeatedly, packaged so that each is
a few lines rather than a few hundred:

| Job | What the library gives you |
|---|---|
| Fit a conductance-based model to a recording | Batched Hodgkin–Huxley and half-centre CPG simulators, summary statistics, neural posterior estimation, and the posterior diagnostics that tell you whether to believe the fit |
| Turn an extracellular recording into spike trains | DANDI/NWB loading, filtering, sorting, quality metrics, threshold-based curation, and ground-truth scoring |

The two halves share one convention: **nothing is reported without a check that
could have failed.** Posteriors come with calibration; sortings come with either
a ground-truth comparison or an explicit statement that accuracy is unmeasurable
on that data.

## Installation

```bash
pip install -e ".[sorting,dev]"
```

The core inference stack needs `numpy`, `scipy`, `torch` and
[`sbi`](https://sbi-dev.github.io/sbi/). The `sorting` extra adds
[`spikeinterface`](https://spikeinterface.readthedocs.io/), `pynwb` and `dandi`.
Python ≥ 3.10.

## Quick start

### Infer the parameters of a neuron

```python
import numpy as np, torch
from neuroinfer.models.hodgkin_huxley import HHSimulator, PARAM_NAMES, PRIOR_BOUNDS
from neuroinfer.features import hh_summary_stats
from neuroinfer.inference import build_box_prior, simulate_for_sbi, train_npe

simulator = HHSimulator(seed=0)
prior = build_box_prior(PRIOR_BOUNDS, PARAM_NAMES)

theta, x, budget = simulate_for_sbi(
    prior.sample((10_000,)), simulator.run, hh_summary_stats, chunk_size=1000
)
posterior, _ = train_npe(prior, theta, x, seed=0)

observation = torch.as_tensor(
    hh_summary_stats(simulator.run(np.array([[50., 5., .1, .07, 1000., -60., .01, -70.]])))
)[0]
samples = posterior.sample((5000,), x=observation)
```

The posterior is *amortised*: training once lets you condition on any number of
new recordings without re-simulating.

### Check before believing

```python
from neuroinfer.inference import evaluate_posterior, simulation_based_calibration

theta_test, x_test, _ = simulate_for_sbi(
    prior.sample((200,)), simulator.run, hh_summary_stats, chunk_size=200
)
evaluation = evaluate_posterior(posterior, theta_test, x_test, PRIOR_BOUNDS, PARAM_NAMES)

evaluation["coverage"]["coverage_pooled"]          # empirical vs nominal credible levels
evaluation["shrinkage"]["shrinkage_median"]        # how much each parameter was constrained
evaluation["normalised_error"]["median_overall"]   # 0.25 means "no better than the prior"
```

`evaluate_posterior` draws posterior samples once and derives error, shrinkage,
z-score and coverage from the same draws; the single-metric functions
(`expected_coverage`, `shrinkage_and_zscore`, `point_estimate_error`) remain
available for ad-hoc use.

### Sort a recording

```python
from neuroinfer.sorting import SortingPipeline, load_dandi_recording

recording = load_dandi_recording("000409", "sub-CSHL049/sub-CSHL049_ses-...nwb", stream=True)
pipeline = SortingPipeline(output_dir="runs/session1", sorter_name="spykingcircus2")
run = pipeline.run(recording)

run.n_units_raw, run.n_units_curated, run.timings
```

On synthetic data, score it:

```python
from neuroinfer.sorting import make_ground_truth_recording, compare_to_ground_truth, SyntheticConfig

recording, truth = make_ground_truth_recording(SyntheticConfig(duration_s=60, noise_level=5.0))
run = SortingPipeline(output_dir="runs/gt", sorter_name="spykingcircus2").run(recording)
compare_to_ground_truth(truth, pipeline.sorting)["accuracy_mean"]
```

### Command line

```bash
neuroinfer infer-hh  --budget 10000 --evaluate 200 --output runs/hh
neuroinfer infer-cpg --budget 10000 --output runs/cpg
neuroinfer sort --sorter spykingcircus2 --nwb session.nwb --output runs/sort
neuroinfer sort --dandiset 000409 --asset sub-X/sub-X_ses-Y_ecephys.nwb --output runs/dandi
```

## Tutorials

Runnable notebooks in [`docs/tutorials/`](docs/tutorials/):

1. **[Inferring Hodgkin–Huxley parameters](docs/tutorials/01_hodgkin_huxley_inference.ipynb)** — the full workflow from prior to calibrated posterior, including what an uninformative marginal looks like.
2. **[CPG degeneracy](docs/tutorials/02_cpg_degeneracy.ipynb)** — which conductances a rhythm actually constrains, and the compensation structure between those it does not.
3. **[Spike sorting](docs/tutorials/03_spike_sorting.ipynb)** — the sorting pipeline on ground truth and on DANDI, and why only one of them yields an accuracy number.

Rebuild them with `python docs/build_tutorials.py --execute`.

## What's in the box

```
src/neuroinfer/
├── models/          hodgkin_huxley.py, cpg.py        batched simulators
├── features/        spike_features.py                summary statistics
├── inference/       npe.py, diagnostics.py           posterior estimation + checks
└── sorting/         dandi_io.py, pipeline.py,        recordings to spike trains
                     metrics.py, synthetic.py
experiments/         exp1–exp5                        the benchmarks in the paper
docs/tutorials/      three notebooks
tests/              57 tests (56 fast + 1 end-to-end sorting run)
```

### Design choices worth knowing

**Simulators are batched, not looped.** `HHSimulator.run(theta)` integrates every
parameter set in the batch simultaneously with array operations. This is what
makes a 10⁴-simulation budget a matter of a minute rather than an afternoon.

**Gates are integrated with exponential Euler.** Gating variables stay in [0, 1]
for any step size, so an extreme prior draw degrades accuracy instead of
producing NaN. The Pospischil rate functions' removable singularities are
handled by a series expansion (`_exprel`) rather than by an epsilon fudge.

**Summary statistics never return NaN.** A silent trace yields zeros, not NaN,
because a single NaN row destroys density-estimator training.

**The sorting pipeline records its own provenance.** Every `SortingRun` carries
the preprocessing parameters, curation thresholds, per-stage timings and
recording description, so a unit count can be traced to the configuration that
produced it.

**Failures surface as values, not exceptions.** `SortingPipeline.run` records an
error string rather than raising, so a sweep across sorters completes and
reports which configuration failed. `dandi_io` raises a typed `DandiAccessError`
instead of letting an HTTP traceback escape.

## Reproducing the paper's results

```bash
python experiments/exp1_hh_npe.py            # budget sweep + calibration
python experiments/exp2_cpg_npe.py           # CPG degeneracy
python experiments/exp3_sorting_benchmark.py # sorter × noise benchmark
python experiments/exp4_dandi_access.py      # archive reachability record
python experiments/exp5_feature_ablation.py  # diagnostic-driven feature repair
python experiments/make_figures.py           # figures from the JSON results
```

Each writes a JSON record to `results/`. Figures are regenerated from those
records, so a figure can always be traced to the numbers behind it.

## Checking the paper's claims

The manuscript went through an adversarial review pass, recorded in
[REVIEW_CHECKLIST.md](REVIEW_CHECKLIST.md). Six claims in the first version did
not survive it and were corrected; the open items are listed there too.

The four statistical checks behind those corrections are runnable:

```bash
python experiments/verify_review.py
```

It reads only the JSON records in `results/` and uses only the standard library
— no PyTorch, no SpikeInterface, no network — so it runs anywhere the repository
does, in about a second. It recomputes:

| Check | What it answers |
|---|---|
| Exact binomial tests on coverage | Are the 90% and 95% deficits distinguishable from nominal at `n_test = 200`? (No.) |
| Benjamini-Hochberg on the SBC p-values | Does any parameter's rank-uniformity rejection survive correction for one test per parameter? (No.) |
| Per-unit sorting accuracy | Is any ground-truth unit undetected in every run, and what ceiling does that impose? (Unit 7; 0.917.) |
| Shrinkage against the ablation's run-to-run scale | Which per-parameter movements are larger than noise? (Five of eight.) |

A recording of that script running is at
[`docs/media/review-verification.mp4`](docs/media/review-verification.mp4)
(24 seconds). It was recorded on a two-core cloud container — the same class of
machine the experiments were run on, and not the author's laptop — using
`verify_review.py --delay 0.05` for pacing. The numbers on screen are the
script's own output against the records in this repository.

## Replicating the open items

Three items in the review are open because they need compute rather than
argument: replicate seeds, an independently drawn test set per budget, and a
check on whether ground-truth unit 7 has a detectable template at all.

[`notebooks/replication.ipynb`](notebooks/replication.ipynb) runs all three. It
installs this package from the repository, so nothing needs uploading
alongside it, and it is resumable — each `(seed, budget)` condition writes its
own JSON before the next starts, which matters on a session with a wall-clock
limit. Open it in Colab directly from GitHub:

```
https://colab.research.google.com/github/Seven7949/neuroinfer/blob/main/notebooks/replication.ipynb
```

or upload it to Kaggle with the GPU accelerator on. Start with `QUICK = True`,
which runs the 1,000-simulation budget on one seed in a few minutes and proves
the pipeline end to end before committing to the full sweep.

The full sweep will not finish in one session. Each `(seed, budget)` condition
is written to disk as it completes and read back on the next pass, so re-running
the notebook resumes rather than repeats — but only if the results outlive the
session. On Colab that needs the Drive mount in section 2, which is on by
default (`USE_DRIVE = True`); `/content` is wiped when a runtime recycles. Keep
re-running after each disconnect until the final cell reports every condition
complete.

Do not run it on a laptop. The published 20,000-simulation condition needed
654 s of training on two cores and its calibration stage exceeded a two-hour
wall clock; three seeds of it is a different proposition again.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for the development setup, what is in
scope, and the standard new diagnostics are held to. Issues and pull requests
are welcome; negative results especially.

## Testing

```bash
pytest -m "not slow"   # 56 fast tests
pytest                 # adds the end-to-end sorting test
```

## Citing

See `CITATION.cff`. The underlying methods should be cited directly: `sbi`
(Tejero-Cantero et al., 2020; Boelts et al., 2025) for neural posterior
estimation, SpikeInterface (Buccino et al., 2020) for sorting, and the DANDI
Archive for data.

## License

BSD 3-Clause.
