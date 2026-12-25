"""Neural posterior estimation for mechanistic neuron models.

Thin, documented wrappers around the ``sbi`` toolbox that remove the
boilerplate normally repeated in every project: building a box prior from named
bounds, running a simulator in memory-bounded chunks, mapping raw traces to
summary statistics, training a density estimator, and persisting the result.

The design keeps ``sbi`` objects visible rather than hiding them, so anything
the toolbox supports (alternative density estimators, embedding networks,
sequential rounds) stays reachable.
"""

from __future__ import annotations

import pickle
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from sbi.inference import NPE
from sbi.utils import BoxUniform

__all__ = [
    "NullTracker",
    "SimulationBudget",
    "build_box_prior",
    "load_posterior",
    "save_posterior",
    "simulate_for_sbi",
    "train_npe",
]


class NullTracker:
    """A metrics tracker that discards everything it is given.

    ``sbi`` defaults to a TensorBoard tracker that writes event files into
    ``./sbi-logs`` and keeps the file handle open for the whole run. That makes
    an ordinary filesystem operation - moving or clearing a log directory -
    fatal to training that may already be an hour in: the writer thread raises
    ``FileNotFoundError`` and takes the run down with it.

    Training metrics are returned in the summary dictionary regardless of the
    tracker, so nothing observable is lost by discarding them. Pass an explicit
    ``tracker`` to :func:`train_npe` to opt back into TensorBoard.
    """

    log_dir = ""

    def log_metric(self, name: str, value: float, step: int | None = None) -> None:
        """Discard a single metric."""
        return

    def log_metrics(self, metrics: dict, step: int | None = None) -> None:
        """Discard a batch of metrics."""
        return

    def log_params(self, params: dict) -> None:
        """Discard run parameters."""
        return

    def add_figure(self, name: str, figure, step: int | None = None) -> None:
        """Discard a figure."""
        return

    def flush(self) -> None:
        """No buffer to flush."""
        return

    def close(self) -> None:
        """No handle to close, which is the point of this class."""
        return


@dataclass
class SimulationBudget:
    """Record of what a simulation run actually cost."""

    n_simulations: int
    wall_seconds: float
    n_valid: int

    @property
    def simulations_per_second(self) -> float:
        """Simulation throughput, or NaN when no wall time was recorded."""
        return self.n_simulations / self.wall_seconds if self.wall_seconds > 0 else float("nan")

    def as_dict(self) -> dict[str, float]:
        """Serialisable record of the budget, with throughput added."""
        d = asdict(self)
        d["simulations_per_second"] = self.simulations_per_second
        return d


def build_box_prior(
    bounds: dict[str, tuple[float, float]], names: tuple[str, ...] | None = None
) -> BoxUniform:
    """Build a uniform box prior from named ``(low, high)`` bounds.

    Parameters
    ----------
    bounds
        Mapping from parameter name to inclusive bounds.
    names
        Optional explicit ordering. Defaults to the mapping's own order, which
        must match the order the simulator expects.
    """
    names = names or tuple(bounds)
    low = torch.tensor([bounds[n][0] for n in names], dtype=torch.float32)
    high = torch.tensor([bounds[n][1] for n in names], dtype=torch.float32)
    if torch.any(high <= low):
        bad = [n for n in names if bounds[n][1] <= bounds[n][0]]
        raise ValueError(f"non-positive prior width for: {bad}")
    return BoxUniform(low=low, high=high)


def simulate_for_sbi(
    theta: torch.Tensor | np.ndarray,
    simulator: Callable[[np.ndarray], np.ndarray],
    summarise: Callable[[np.ndarray], np.ndarray],
    chunk_size: int = 500,
    verbose: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, SimulationBudget]:
    """Run ``simulator`` over ``theta`` in chunks and summarise the output.

    Chunking matters: a batch of 10^4 traces at microsecond resolution does not
    fit in memory, but the summary vector for the same batch is tiny. Each chunk
    is simulated, summarised, and discarded.

    Non-finite summary rows (a diverged integration, say) are dropped from both
    ``theta`` and ``x`` so they never reach the density estimator; the count of
    surviving rows is reported in the returned budget.

    Returns
    -------
    (theta, x, budget)
        Parameter and summary tensors of matching length, plus timing.
    """
    theta_np = theta.numpy() if isinstance(theta, torch.Tensor) else np.asarray(theta)
    n_total = theta_np.shape[0]
    chunks: list[np.ndarray] = []
    start = time.perf_counter()

    for begin in range(0, n_total, chunk_size):
        block = theta_np[begin : begin + chunk_size]
        chunks.append(summarise(simulator(block)))
        if verbose:
            done = min(begin + chunk_size, n_total)
            elapsed = time.perf_counter() - start
            print(
                f"  simulated {done}/{n_total} ({done / n_total:.0%}) "
                f"in {elapsed:.1f}s",
                flush=True,
            )

    x_np = np.concatenate(chunks, axis=0)
    wall = time.perf_counter() - start

    finite = np.isfinite(x_np).all(axis=1)
    budget = SimulationBudget(
        n_simulations=n_total, wall_seconds=wall, n_valid=int(finite.sum())
    )
    return (
        torch.as_tensor(theta_np[finite], dtype=torch.float32),
        torch.as_tensor(x_np[finite], dtype=torch.float32),
        budget,
    )


def train_npe(
    prior: BoxUniform,
    theta: torch.Tensor,
    x: torch.Tensor,
    density_estimator: str = "nsf",
    training_batch_size: int = 200,
    show_progress: bool = False,
    seed: int | None = None,
    tracker=None,
    sample_with: str = "direct",
    posterior_kwargs: dict | None = None,
    **train_kwargs,
):
    """Train a neural posterior estimator and return the amortised posterior.

    Parameters
    ----------
    density_estimator
        Flow family passed to ``sbi``; ``"nsf"`` (neural spline flow) is the
        default because it handles the multi-modal, boundary-constrained
        posteriors typical of conductance-based models better than a masked
        autoregressive flow.
    sample_with
        How the returned posterior draws samples. ``"direct"`` (the default,
        and what every published result in this repository used) draws from
        the flow and rejects anything outside the prior box. That rejection is
        the cost centre of calibration, and it degrades badly with simulation
        budget: in one replication run the 20,000-simulation condition reported
        0.118% acceptance -- roughly 800 proposals discarded per sample kept --
        and did not finish inside a twelve-hour limit.

        Pass ``"mcmc"`` when that happens. It samples the same trained flow by
        MCMC instead, so cost no longer depends on how much mass the flow puts
        outside the prior. Note that this changes the object being sampled, not
        merely its speed: a posterior sampled by MCMC is not guaranteed to
        match one sampled by rejection, so simulation-based calibration run
        under one does not transfer to the other. Report which was used.
    posterior_kwargs
        Extra keyword arguments for ``sbi``'s ``build_posterior``. To tune the
        MCMC sampler, pass a parameter object rather than the loose
        ``mcmc_method``/``mcmc_parameters`` keywords, which ``sbi`` deprecated
        in 0.29::

            from sbi.inference.posteriors.posterior_parameters import (
                MCMCPosteriorParameters,
            )

            train_npe(
                ...,
                sample_with="mcmc",
                posterior_kwargs={
                    "posterior_parameters": MCMCPosteriorParameters(
                        method="slice_np_vectorized", num_chains=4
                    )
                },
            )

        Left empty by default.

    Returns
    -------
    (posterior, training_summary)
        The amortised ``DirectPosterior`` and the estimator's training log.
    """
    if seed is not None:
        torch.manual_seed(seed)
    inference = NPE(
        prior=prior,
        density_estimator=density_estimator,
        tracker=tracker if tracker is not None else NullTracker(),
    )
    inference.append_simulations(theta, x)
    estimator = inference.train(
        training_batch_size=training_batch_size,
        show_train_summary=show_progress,
        **train_kwargs,
    )
    posterior = inference.build_posterior(
        estimator, sample_with=sample_with, **(posterior_kwargs or {})
    )
    return posterior, inference.summary


def save_posterior(posterior, path: str | Path) -> Path:
    """Persist a trained posterior with :mod:`pickle`."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        pickle.dump(posterior, fh)
    return path


def load_posterior(path: str | Path):
    """Load a posterior written by :func:`save_posterior`."""
    with Path(path).open("rb") as fh:
        return pickle.load(fh)
