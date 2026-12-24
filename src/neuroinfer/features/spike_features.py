"""Summary statistics for voltage traces.

Simulation-based inference compares simulated and observed data through a
low-dimensional summary vector. Two extractors are provided:

* :func:`hh_summary_stats` - seven statistics for single-neuron step-current
  responses, following Goncalves et al. (2020): spike count, resting-potential
  mean and standard deviation, and the first four moments of the membrane
  potential during stimulation.
* :func:`cpg_summary_stats` - eight statistics describing a two-cell rhythm:
  burst period and its variability, duty cycle, spikes per burst, intra-burst
  firing rate, inter-cell phase lag, firing asymmetry, and an alternation index.

Both operate on batches and never raise on degenerate input: a silent trace
yields zeros for the spike-dependent entries rather than NaN, because NaN
propagates into the density estimator and destroys training.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "CPG_FEATURE_NAMES",
    "HH_FEATURE_NAMES",
    "cpg_summary_stats",
    "detect_bursts",
    "detect_spikes",
    "hh_summary_stats",
]

HH_FEATURE_NAMES: tuple[str, ...] = (
    "n_spikes",
    "v_rest_mean",
    "v_rest_std",
    "v_stim_mean",
    "v_stim_std",
    "v_stim_skew",
    "v_stim_kurtosis",
)

CPG_FEATURE_NAMES: tuple[str, ...] = (
    "burst_period",
    "period_cv",
    "duty_cycle",
    "spikes_per_burst",
    "intraburst_rate",
    "phase_lag",
    "firing_asymmetry",
    "alternation_index",
)


def detect_spikes(trace: np.ndarray, threshold: float = -10.0) -> np.ndarray:
    """Count upward threshold crossings along the last axis."""
    above = trace > threshold
    return np.sum(np.diff(above.astype(np.int8), axis=-1) == 1, axis=-1)


def _spike_indices(trace_1d: np.ndarray, threshold: float = -10.0) -> np.ndarray:
    above = (trace_1d > threshold).astype(np.int8)
    return np.flatnonzero(np.diff(above) == 1) + 1


def detect_bursts(
    spike_idx: np.ndarray, dt: float, max_isi: float = 100.0, min_spikes: int = 2
) -> list[tuple[int, int]]:
    """Group spike indices into bursts.

    Spikes separated by less than ``max_isi`` milliseconds belong to the same
    burst. Groups with fewer than ``min_spikes`` members are discarded, which
    removes isolated spikes that would otherwise inflate the burst count.

    Returns
    -------
    list of (start_index, end_index)
        Inclusive index bounds of each accepted burst.
    """
    if spike_idx.size == 0:
        return []
    gaps = np.diff(spike_idx) * dt
    split_at = np.flatnonzero(gaps > max_isi) + 1
    groups = np.split(spike_idx, split_at)
    return [(int(g[0]), int(g[-1])) for g in groups if g.size >= min_spikes]


def hh_summary_stats(
    traces: np.ndarray,
    dt: float = 0.01,
    stim_start: float = 10.0,
    stim_end: float = 110.0,
    threshold: float = -10.0,
) -> np.ndarray:
    """Compute the seven Hodgkin-Huxley summary statistics.

    Parameters
    ----------
    traces
        Membrane potentials of shape ``(n_sims, n_steps)``.

    Returns
    -------
    np.ndarray
        Summary statistics of shape ``(n_sims, 7)``, ordered as
        :data:`HH_FEATURE_NAMES`.
    """
    traces = np.atleast_2d(np.asarray(traces, dtype=np.float64))
    i0, i1 = int(stim_start / dt), int(stim_end / dt)

    rest = traces[:, :i0]
    stim = traces[:, i0:i1]

    n_spikes = detect_spikes(stim, threshold).astype(np.float64)
    v_rest_mean = rest.mean(axis=1)
    v_rest_std = rest.std(axis=1)

    mu = stim.mean(axis=1)
    sd = stim.std(axis=1)
    safe_sd = np.where(sd > 1e-9, sd, 1.0)
    centred = stim - mu[:, None]
    skew = np.mean((centred / safe_sd[:, None]) ** 3, axis=1)
    kurt = np.mean((centred / safe_sd[:, None]) ** 4, axis=1) - 3.0

    out = np.column_stack([n_spikes, v_rest_mean, v_rest_std, mu, sd, skew, kurt])
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def cpg_summary_stats(
    traces: np.ndarray,
    dt: float = 0.2,
    threshold: float = -10.0,
    max_isi: float = 100.0,
    smooth_ms: float = 80.0,
) -> np.ndarray:
    """Compute the eight half-centre rhythm statistics.

    Parameters
    ----------
    traces
        Membrane potentials of shape ``(n_sims, 2, n_steps)``.
    dt
        Sampling interval of the stored trace in milliseconds.

    Returns
    -------
    np.ndarray
        Summary statistics of shape ``(n_sims, 8)``, ordered as
        :data:`CPG_FEATURE_NAMES`.
    """
    traces = np.asarray(traces, dtype=np.float64)
    if traces.ndim != 3 or traces.shape[1] != 2:
        raise ValueError("expected traces of shape (n_sims, 2, n_steps)")

    n_sims = traces.shape[0]
    win = max(int(smooth_ms / dt), 1)
    kernel = np.ones(win) / win
    out = np.zeros((n_sims, 8), dtype=np.float64)

    for j in range(n_sims):
        v0, v1 = traces[j, 0], traces[j, 1]
        idx0, idx1 = _spike_indices(v0, threshold), _spike_indices(v1, threshold)
        bursts0 = detect_bursts(idx0, dt, max_isi)
        bursts1 = detect_bursts(idx1, dt, max_isi)

        if len(bursts0) >= 2:
            onsets = np.array([b[0] for b in bursts0], dtype=np.float64) * dt
            periods = np.diff(onsets)
            period = float(np.mean(periods))
            period_cv = float(np.std(periods) / period) if period > 0 else 0.0
            durations = np.array([(b[1] - b[0]) * dt for b in bursts0])
            duty = float(np.mean(durations) / period) if period > 0 else 0.0
            per_burst = np.array(
                [np.sum((idx0 >= b[0]) & (idx0 <= b[1])) for b in bursts0], dtype=np.float64
            )
            spikes_per_burst = float(np.mean(per_burst))
            with np.errstate(divide="ignore", invalid="ignore"):
                rates = np.where(durations > 0, (per_burst - 1) / (durations / 1000.0), 0.0)
            intraburst_rate = float(np.mean(np.nan_to_num(rates)))
        else:
            period = period_cv = duty = spikes_per_burst = intraburst_rate = 0.0

        # Phase lag: position of the nearest cell-1 burst onset within the
        # cell-0 cycle, expressed as a fraction of the period.
        if len(bursts0) >= 2 and len(bursts1) >= 1 and period > 0:
            o0 = np.array([b[0] for b in bursts0], dtype=np.float64) * dt
            o1 = np.array([b[0] for b in bursts1], dtype=np.float64) * dt
            lags = []
            for t0 in o0[:-1]:
                later = o1[o1 >= t0]
                if later.size:
                    lags.append(((later[0] - t0) % period) / period)
            phase_lag = float(np.mean(lags)) if lags else 0.0
        else:
            phase_lag = 0.0

        n0, n1 = float(idx0.size), float(idx1.size)
        firing_asymmetry = float(abs(n0 - n1) / (n0 + n1)) if (n0 + n1) > 0 else 1.0

        if n0 > 2 and n1 > 2:
            e0 = np.convolve((v0 > threshold).astype(np.float64), kernel, "same")
            e1 = np.convolve((v1 > threshold).astype(np.float64), kernel, "same")
            if e0.std() > 1e-9 and e1.std() > 1e-9:
                alternation = float(-np.corrcoef(e0, e1)[0, 1])
            else:
                alternation = 0.0
        else:
            alternation = 0.0

        out[j] = [
            period,
            period_cv,
            duty,
            spikes_per_burst,
            intraburst_rate,
            phase_lag,
            firing_asymmetry,
            alternation,
        ]

    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
