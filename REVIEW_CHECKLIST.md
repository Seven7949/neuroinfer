# Adversarial review pass — neuroinfer paper

An adversarial rigor pass applied to this paper's own claims, in the same
spirit as the one in the learning-rule-identifiability project. Every number
below is recomputed from `results/` and `paper/results_macros.tex`.

Status key: **open** (not yet addressed) · **partial** · **done**

---

## P1 — The headline claim is not statistically supported · done

The paper's central claim is that accuracy improves with simulation budget
while calibration does not follow it. The calibration half rests on the 90% and
95% coverage sitting below nominal. Recomputed as exact binomial tests against
n = 200:

| Level | Budget | Observed | Nominal | Exact p |
|---|---|---|---|---|
| 90% | 1,000 | 0.869 (174/200) | 0.90 | 0.157 |
| 90% | 5,000 | 0.870 (174/200) | 0.90 | 0.157 |
| 90% | 20,000 | 0.869 (174/200) | 0.90 | 0.157 |
| 95% | 1,000 | 0.920 (184/200) | 0.95 | 0.071 |
| 95% | 5,000 | 0.928 (186/200) | 0.95 | 0.192 |
| 95% | 20,000 | 0.924 (185/200) | 0.95 | 0.105 |

Not one deficit reaches significance at 0.05. The paper lists "reported with
binomial standard errors" among the diagnostics but states no interval in the
results text and performs no test. The deficits are 1.4–2.0 SE.

The defensible version of the claim is weaker and still interesting: coverage
is *flat* across a twentyfold budget increase while accuracy improves by a third.
Flatness is well supported. "The tails are a little too narrow" is not.

**Fix:** state the binomial CI on every coverage figure; recast the claim as
flatness rather than deficit; or raise n_test until the deficit can be tested.
At the observed effect size, detecting a 3-point deficit at 90% with 80% power
needs roughly n = 800.

## P2 — SBC does not survive multiple-comparison correction · done

`results/exp1_sbc_pvals_20000.json` holds eight p-values:

```
0.161  0.109  0.735  0.858  0.710  0.305  0.0165  0.0079
```

The paper reports "rank uniformity is not rejected for 6 of 8 parameters" and
quotes the minimum as 0.008. Under Benjamini-Hochberg at FDR 0.05 the rank-1
threshold is 0.00625 and the rank-2 threshold is 0.0125; both candidates fail.
Bonferroni gives the same answer. **Corrected, 8 of 8 parameters pass.**

Expected false positives across eight uncorrected tests at α = 0.05 is 0.4, so
observing two is unremarkable.

This is the same issue the learning-rule project fixed with a grid-wide BH
correction. Applying one standard across both projects matters, because a
reviewer who reads both will notice the asymmetry.

The CPG has the same structure: 6 of 7 pass uncorrected, m = 7.

**Fix:** report BH-corrected SBC results, and say plainly that no parameter's
rank uniformity is rejected after correction.

## P3 — The shared test set makes "coverage is flat" partly circular · partial

By design the held-out set "is generated once and reused across conditions so
comparisons are like-for-like." That is right for comparing accuracy. But it
means the three coverage figures are computed on the *same* 200 cases, so they
are strongly correlated, and the near-identity of 0.869 / 0.870 / 0.869 is in
part a property of that one test-set draw rather than three independent
confirmations.

**Fix:** either draw an independent held-out set per budget and report the
spread, or state explicitly that the coverage stability is within-test-set and
therefore not independent evidence.

## P4 — The paper contradicts its own noise floor · done

Section V-D concludes that a shrinkage change of 0.088 on an unrelated
parameter is "the scale at which differences in this setting stop meaning
anything." Three per-parameter findings in Section V-C move by less than that:

| Parameter | 1,000 | 20,000 | Δ | vs 0.088 floor |
|---|---|---|---|---|
| gbar_Na | 0.072 | 0.609 | +0.537 | above |
| gbar_K | 0.258 | 0.607 | +0.349 | above |
| V_T | 0.580 | 0.948 | +0.368 | above |
| E_leak | 0.762 | 0.929 | +0.167 | above |
| g_leak | 0.495 | 0.792 | +0.297 | above |
| **gbar_M** | 0.150 | 0.225 | **+0.075** | **below** |
| **tau_max** | 0.107 | 0.050 | **−0.057** | **below** |
| **sigma** | 0.001 | 0.051 | **+0.050** | **below** |

"The M-current time constant ends at shrinkage 0.050, having started at
0.107 — it moves the wrong way" is a movement of 0.057, below the paper's own
stated noise floor. The same applies to gbar_M's improvement and sigma's.

**Fix:** drop the directional reading of tau_max, or establish the noise floor
properly with repeated seeds instead of inferring it from a single ablation pair.

## P5 — Two coverage figures get opposite verdicts and are indistinguishable · done

The HH 90% coverage (0.869, n = 200) is presented as evidence that calibration
does not follow accuracy. The CPG 90% coverage (0.890, n = 100) is presented as
"well calibrated." Fisher exact on 174/200 vs 89/100 gives **p = 0.711** — the
two are not distinguishable. Two verdicts, one effect.

**Fix:** apply one threshold to both, and let it fall where it falls.

## P6 — The sorting benchmark contains a unit no sorter ever detects · resolved

In `results/exp3_sorting_benchmark.json`, `accuracy_per_unit` index 7 is `0`
in **all eight runs** — both sorters, all four noise levels, including 2.5 µV
where everything else is at or near 1.0.

The recording is generated once with a single fixed seed (`SEED = 20261213` in
`experiments/exp3_sorting_benchmark.py`) and reused across the sweep, so the
same unit is undetectable throughout. The practical consequence:

- Maximum attainable mean accuracy is **11/12 = 0.9167**.
- Reported low-noise accuracy is 0.916 (SpyKING CIRCUS 2) and 0.914
  (Tridesclous 2) — i.e. both sorters are at ceiling, *exactly*.
- The paper says both are "close to ceiling at low noise" without stating that
  the ceiling is 0.917 rather than 1.0, or why.

A ground-truth unit invisible to two independent sorters at the lowest noise
level is more likely a generator artefact — a low-amplitude template, or one
sited away from the probe — than a shared algorithmic failure.

**Resolved.** The check has been run (`notebooks/replication.ipynb`, section 5,
on the published recording: `SyntheticConfig(noise_level=2.5, seed=20261213)`).
Unit 7 fires normally — 611 spikes, in line with every other unit — but its
template is **6.8 uV peak-to-peak**, against 35.6 uV for the next smallest unit
and 437.9 uV for the largest:

| unit | peak-to-peak (uV) | spikes |
|---|---|---|
| 0 | 204.6 | 585 |
| 1 | 55.1 | 639 |
| 2 | 194.3 | 579 |
| 3 | 51.2 | 560 |
| 4 | 99.9 | 599 |
| 5 | 35.6 | 633 |
| 6 | 111.2 | 603 |
| **7** | **6.8** | **611** |
| 8 | 437.9 | 627 |
| 9 | 35.6 | 612 |
| 10 | 47.7 | 596 |
| 11 | 163.6 | 579 |

At the lowest noise level tested that is an SNR of roughly 2.7, already below
the pipeline's own SNR > 4 curation threshold, and roughly 1.4, 0.7 and 0.34 at
5, 10 and 20 uV. The template is a property of the generated recording and does
not vary with noise, which is exactly why the unit is missed in all eight runs
rather than only the noisy ones.

So the unit is undetectable by construction. The 0.917 ceiling is a property of
the recording, not a shared failure of two sorters, and the manuscript's
statement that "we have not established which" can now be replaced with this.

**Still worth doing:** repeat across seeds to confirm the dud unit is a draw of
this particular seed rather than a systematic property of the generator.

## P7 — Well-detected fraction carries no discriminating signal · done

`well_detected_fraction` is identical for both sorters at every noise level:
0.917, 0.917, 0.833, 0.500. With 12 ground-truth units the metric moves only in
steps of 1/12 ≈ 8.3%, so collisions are expected. It is not a bug, but the
paper treats it as independent evidence alongside accuracy (Fig. 6b), and it
separates the sorters nowhere.

**Fix:** say that the metric does not discriminate at this unit count, or drop
the panel.

## P8 — Single seed throughout, no replicates · partial

- One training run per budget condition.
- One synthetic recording per (sorter, noise) cell — `n_runs = 8` is
  2 sorters × 4 noise levels, not 8 repeats.
- The run-to-run noise estimate in P4 comes from a single pair of runs.

The claim that SpyKING CIRCUS 2 and Tridesclous 2 "separate at 10 µV"
(0.880 vs 0.810) rests on one recording each, with no error bars. The
learning-rule project runs 3–5 seeds per condition; this one runs 1.

**Fix:** 3+ seeds per condition, report the spread. This is the single change
that would do most for the paper's credibility.

## P9 — Budget is confounded with training effort · partial

Training time: 10 s at 1,000 simulations, 248 s at 5,000, 654 s at 20,000. The
jump from 10 s to 248 s is 25× for 5× the data, which suggests sbi's default
early stopping fired almost immediately at the smallest budget. If the 1,000
posterior is undertrained rather than data-limited, the budget curve partly
measures training effort rather than simulation count.

**Fix:** report epochs completed and the early-stopping trigger per condition,
or fix the epoch count across budgets.

## P10 — "Minutes of laptop time" is contradicted later · done

Section IV-B says the budgets are "minutes of laptop time, not hours of cluster
time." Section VI-C reports that the calibration stage at the 20,000 budget did
not finish inside a two-hour wall-clock limit. Both cannot be read as describing
the same pipeline. The setup section also specifies a two-core cloud container,
not a laptop.

**Fix:** scope the claim to simulation (where it holds: ~508 sims/s) and state
the pipeline cost honestly.

## P11 — The tau_max explanation does not match the number it explains · done

The mechanistic account — "the reference neuron has a small M-type conductance,
so the current whose kinetics tau_max sets barely flows" — is about the single
reference observation. The shrinkage and error figures quoted beside it are
aggregates over 200 held-out cases drawn from the prior, across which gbar_M
varies over its full range. A property of one observation cannot explain an
aggregate over 200.

**Fix:** either quote the reference-observation shrinkage, or give an
explanation that holds across the prior.

## P12 — AI use disclosure is a submission risk, not a methods flaw · open

The disclosure states that an AI system "wrote the library code, designed and
ran the experiments, verified the bibliographic records against primary
sources, and drafted the text," with the author reviewing. Venue policies vary
and several would question authorship where experimental design is included.

This also bears on the mentorship and supervision route: both LFX and GSoC, and
any supervisor conversation, assume you can defend every choice in the work
yourself. The honesty of the disclosure is right. The exposure is practical.

**Fix:** check the target venue's policy before submission, and be able to
derive every number in the paper unaided.

---

## What holds up

Worth recording, because an adversarial pass that finds only faults is not
calibrated either:

- **The degeneracy result is sound.** The posterior-predictive check is the
  strongest evidence in the paper: 15.9% of prior draws produce alternating
  bursting against 99.0% of posterior draws. That is a large effect that needs
  no significance test, and it supports the claim that the combination is
  identified while components are not.
- **The CPG compensation structure** (g_leak / g_syn at −0.65) reproduces a
  known result from an independent method.
- **The unit-count divergence holds.** Tridesclous 2 returns exactly 12 units
  from a 12-unit recording at 20 µV while recovering half of them — a plausible
  count and a correct count genuinely differ, and only ground truth separates
  them. This claim survives the pass intact.
- **The refuted ablation is reported honestly** and is the paper's best
  methodological moment.
- **The DANDI limitation** is recorded as a dated artefact rather than buried.
- **Provenance** — every number injected from JSON records rather than typed —
  is what made this review possible at all.


---

## P13 — A hardcoded scratch path made one experiment unrunnable · done

`experiments/exp3_sorting_benchmark.py` set its working directory to an
absolute path from the machine the experiments were run on:

```python
WORK = Path("/tmp/claude-0/s/968253142866/scratchpad/exp3_runs")
```

That directory does not exist anywhere else, so the sorting benchmark — one of
five experiment scripts, behind Table 2, Fig. 6 and the unit-count argument in
the Discussion — could not be re-run by any reader. In a paper whose stated
discipline is that every figure traces to the run that produced it and whose
Data and Code Availability section offers the scripts for exactly that purpose,
this is the most serious reproducibility defect found in the pass, and it was
invisible from the manuscript.

**Fixed:** the path now resolves to the system temporary directory, overridable
with `NEUROINFER_WORK`.

**Worth doing next:** a clean-checkout smoke test that runs each
`experiments/*.py` far enough to fail on a missing path, so this class of bug
cannot ship again. No other hardcoded absolute path remains in the repository.

---

## Record of this pass

- Statistical corrections applied to the manuscript: P1, P2, P4, P5, P7, P10, P11.
- Stated as limitations, pending the re-runs they need: P3, P8, P9.
- Resolved by running the check: P6 (unit 7 is undetectable by construction).
- Code fix: P13.
- Open: P12 (venue policy on AI use).
- `experiments/make_macros.py` now computes the Benjamini-Hochberg counts,
  exact binomial p-values, Wilson intervals, the never-detected unit count and
  the attainable accuracy ceiling, so every new number in the manuscript is
  generated from the records rather than typed by hand, as the rest already were.
- The manuscript compiles: 10 pages, no errors.


---

## P14 — `train_npe` cannot use a GPU · open

`src/neuroinfer/` contains no device handling at all: no `cuda`, no
`torch.device`, no `.to(device)`. `train_npe` constructs sbi's `NPE` without a
`device` argument, and its `**train_kwargs` are forwarded to `inference.train()`
rather than to the constructor, so a caller cannot override it either. Every
run is therefore CPU-bound regardless of the hardware underneath.

This was found while configuring a Kaggle session: the accelerator dialog warns
that enabling a GPU *reduces* the available CPU count, which would have made
the replication sweep strictly slower while consuming the weekly GPU quota for
nothing. The accelerator was left off.

**Fix:** add a `device` parameter to `train_npe`, pass it to `NPE(...)`, and
default to `"cuda" if torch.cuda.is_available() else "cpu"`. Small change, and
it is a prerequisite for both items below.

## Where a GPU would actually change the work

Two of the manuscript's own limitations are blocked on GPU access rather than
on ideas, and both are now reachable on free hosted hardware:

- **Kilosort4 as a third sorter.** The Limitations section records that the
  comparison covers only sorters installing without external binaries, and that
  Kilosort was "outside the environment available here". Kilosort4 is
  pip-installable and needs about 8 GB of GPU RAM (12 GB recommended), which a
  hosted T4 provides. It reaches the pipeline through the same SpikeInterface
  interface the existing benchmark uses, so it drops into the synthetic
  ground-truth harness as a third sorter. Note that the Kilosort authors do not
  support the SpikeInterface route; if it misbehaves, run Kilosort4 directly.
- **Learned summary embeddings.** The Limitations section argues that a learned
  embedding is the more promising route than hand-repairing the resting-potential
  statistic, after the ablation refuted that repair. sbi supports an
  `embedding_net` on NPE, including time-series architectures (a causal CNN for
  local structure, a transformer for global structure). Training one over raw
  voltage traces instead of the seven hand-designed statistics is genuinely
  GPU-bound, and it directly tests the question the paper leaves open: whether
  the noise amplitude is unrecoverable because the traces lack the information,
  or because the summary statistics discard it.

Neither is scheduled. Both need P14 first.

## Replication run — COMPLETE (2026-12-26)

Three seeds on Kaggle (free tier, CPU only, no accelerator), each with its own
independently drawn held-out set, n_test = 200, n_post = 1,000.

| seed | budget | err | cov90 | wall clock |
|---|---|---|---|---|
| 20261213 | 1,000 | 0.175 | 0.885 | 96 s |
| 20261213 | 5,000 | 0.136 | 0.879 | 5,640 s |
| 20261213 | 20,000 | — | — | killed at the 12 h limit |
| 20261214 | 1,000 | 0.165 | 0.891 | 859 s |
| 20261214 | 5,000 | 0.136 | 0.902 | 520 s |
| 20261215 | 1,000 | 0.164 | 0.886 | 89 s |
| 20261215 | 5,000 | 0.145 | 0.883 | 261 s |

Aggregated across seeds (mean +- sd, 95% CI of the mean, t with 2 df):

| budget | err | cov90 |
|---|---|---|
| 1,000 | 0.168 +- 0.006, CI [0.153, 0.183] | 0.887 +- 0.003, CI [0.879, 0.895] |
| 5,000 | 0.139 +- 0.005, CI [0.126, 0.152] | 0.888 +- 0.012, CI [0.857, 0.919] |

Published single-seed figures: err 0.179 / 0.132 / 0.119, cov90 0.869 at all
three budgets.

### What three seeds support, and what they do not

Paired across seeds, so each seed is its own control:

- **Accuracy improves with budget.** 1,000 to 5,000 lowers normalised error by
  0.029 on average; t(2) = +5.02, p = 0.037. Supported.
- **Coverage does not move with budget.** Mean paired change -0.0007;
  t(2) = -0.13, p = 0.908. This is the paper's flatness claim, now with
  replicate variance behind it, and it is the strongest result of the three
  seeds.
- **Coverage vs nominal 0.90: not established.** Seed-level mean 0.8877
  +- 0.0078, t(2) = -2.76, p = 0.110. The 95% CI of the mean is
  [0.868, 0.907], which contains 0.90.
- **Coverage vs the published 0.869: not established either.** t(2) = +4.17,
  p = 0.053, and that same CI contains 0.869 at its lower edge.

So three seeds narrow the question without settling it. Every one of the six
independent-test-set runs sits above 0.869, which is suggestive, but the
interval still covers both the published value and nominal. Do NOT write that
the replication contradicts the published coverage, or that it confirms
miscalibration. Neither follows. What does follow is that accuracy improves
while coverage stays flat, which is what the paper already says.

### Runtime does not track simulation budget

The 5,000-simulation condition took 5,640 s, 520 s and 261 s on the three
seeds: a 21.6x spread for identical code and identical budget. Within seeds
the direction is not even consistent, with seed 20261214 spending 859 s on
1,000 simulations and 520 s on 5,000.

Cost is set by rejection-sampling leakage, which varies by seed and by
observation, not by how many simulations were used. This is a sharper version
of what the paper already reports from a single run, and it means a
calibration sweep cannot be budgeted in advance. Worth stating in the paper
with these three numbers.

**P3 (shared test set across budgets) — addressed.** Each seed now draws its
own held-out set; the three coverage figures above are independent estimates.

**P15: posterior sampler is the compute bottleneck, not hardware. DONE.**
At 0.118% acceptance the 20,000 condition was unreachable at any core count,
and `train_npe` gave no way to change sampler. It now takes `sample_with`
(default `"direct"`, exactly the published behaviour) and `posterior_kwargs`.
Passing `sample_with="mcmc"` returns an `MCMCPosterior` that samples the same
trained flow without rejecting against the prior box, so cost stops depending
on how much mass the flow puts outside it.

Done at build time, not sample time, deliberately: `MCMCPosterior.sample`
takes the same `(sample_shape, x, show_progress_bars)` call that every site in
`diagnostics.py` already makes, so no diagnostic code changed. Threading
`reject_outside_prior=False` through instead would have touched six call sites
and broken on any non-direct posterior.

Verified: default still returns `DirectPosterior` and is bit-reproducible
under a fixed seed, so every published number stands. Two tests added. Full
suite 59 passed.

Caveat recorded in the paper and the docstring: MCMC samples a different
object than rejection does, so SBC run under one does not transfer to the
other. Any run that switches must say so.
