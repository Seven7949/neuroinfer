# Contributing to neuroinfer

Thanks for considering a contribution. This project has one organising rule, and
it applies to contributions as much as to the library itself: **nothing is
reported without a check that could have failed.**

## Getting set up

```bash
git clone <this repository>
cd neuroinfer
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,sorting]"
pytest -q -m "not slow"
```

The `sorting` extra pulls in SpikeInterface, pynwb and dandi. Without it the
inference half of the library still works and its tests still pass.

## Before you open a pull request

```bash
ruff check src/ tests/ experiments/ docs/
pytest -q                 # include the slow end-to-end sorting test
```

Both run in CI on Python 3.10, 3.11 and 3.12.

## What a good contribution looks like

- **New diagnostics ship with a test that fails when the diagnostic is wrong.**
  A test that only checks the return shape does not establish that the number
  means anything. Where possible, test against a case with a known answer: a
  posterior that returns the prior should score at the uninformative baseline,
  a perfectly calibrated posterior should give uniform ranks.
- **New simulators are batched and seeded.** Simulators take a `(n, d)` array of
  parameters and return `(n, t)` traces, and accept a seed. Inference calls them
  tens of thousands of times, so a per-sample Python loop is not usable.
- **Numbers in docs and the paper are generated, not typed.** The experiment
  scripts write JSON to `results/`, and `experiments/make_macros.py` and
  `experiments/make_figures.py` read from there. If you add a result, add it to
  a record and reference the generated macro.
- **Negative results are welcome.** If a check comes out against the library,
  the finding is the contribution. See the noise-amplitude ablation in the
  paper for the pattern.

## Reporting a problem

Open an issue with the smallest script that reproduces it, the output you got,
the output you expected, and the versions of `neuroinfer`, `sbi`,
`spikeinterface` and Python. For anything involving a trained posterior,
`save_posterior` writes a file that can be attached.

## Scope

The library is deliberately small. Things that belong here: mechanistic
simulators, summary statistics, posterior diagnostics, and the sorting pipeline
with its validation. Things that do not: new inference algorithms (those belong
upstream in `sbi`) and new sorters (those belong in SpikeInterface).

## Conduct

Be decent to each other. Technical disagreement is welcome and personal
hostility is not; maintainers will act on the latter.

## Licence

Contributions are accepted under the BSD 3-Clause licence that covers the
project.
