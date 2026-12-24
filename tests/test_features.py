"""Tests for the summary-statistic extractors."""

import numpy as np
import pytest

from neuroinfer.features import (
    CPG_FEATURE_NAMES,
    HH_FEATURE_NAMES,
    cpg_summary_stats,
    detect_bursts,
    detect_spikes,
    hh_summary_stats,
)


def _synthetic_spike_train(n_steps=12000, spike_at=(2000, 4000, 6000), width=20, baseline=-70.0):
    trace = np.full(n_steps, baseline)
    for idx in spike_at:
        trace[idx : idx + width] = 20.0
    return trace[None, :]


class TestSpikeDetection:
    def test_counts_upward_crossings_only(self):
        trace = _synthetic_spike_train()
        assert detect_spikes(trace)[0] == 3

    def test_silent_trace_has_no_spikes(self):
        assert detect_spikes(np.full((1, 100), -70.0))[0] == 0

    def test_trace_starting_above_threshold_is_not_double_counted(self):
        trace = np.full((1, 100), 20.0)
        assert detect_spikes(trace)[0] == 0


class TestBurstDetection:
    def test_groups_spikes_within_the_isi_limit(self):
        spikes = np.array([0, 10, 20, 2000, 2010, 2020])
        bursts = detect_bursts(spikes, dt=0.2, max_isi=100.0)
        assert len(bursts) == 2

    def test_isolated_spikes_are_discarded(self):
        bursts = detect_bursts(np.array([0, 5000, 10000]), dt=0.2, max_isi=100.0)
        assert bursts == []

    def test_empty_input_returns_no_bursts(self):
        assert detect_bursts(np.array([], dtype=int), dt=0.2) == []


class TestHHSummaryStats:
    def test_returns_seven_named_features(self):
        stats = hh_summary_stats(_synthetic_spike_train())
        assert stats.shape == (1, 7) == (1, len(HH_FEATURE_NAMES))

    def test_spike_count_matches_detection(self):
        stats = hh_summary_stats(_synthetic_spike_train())
        assert stats[0, 0] == 3

    def test_resting_potential_is_measured_before_the_stimulus(self):
        trace = _synthetic_spike_train(baseline=-65.0)
        stats = hh_summary_stats(trace, dt=0.01, stim_start=10.0)
        assert np.isclose(stats[0, 1], -65.0, atol=1e-3)

    def test_constant_trace_yields_no_nan(self):
        stats = hh_summary_stats(np.full((1, 12000), -70.0))
        assert np.isfinite(stats).all()

    def test_accepts_a_one_dimensional_trace(self):
        assert hh_summary_stats(np.full(12000, -70.0)).shape == (1, 7)


class TestCPGSummaryStats:
    def test_returns_eight_named_features(self):
        traces = np.full((2, 2, 5000), -70.0)
        stats = cpg_summary_stats(traces)
        assert stats.shape == (2, 8) == (2, len(CPG_FEATURE_NAMES))

    def test_silent_pair_is_zero_not_nan(self):
        stats = cpg_summary_stats(np.full((1, 2, 5000), -70.0))
        assert np.isfinite(stats).all()
        assert stats[0, 0] == 0.0

    def test_antiphase_bursts_give_positive_alternation(self):
        n = 10000
        traces = np.full((1, 2, n), -70.0)
        for start in range(0, n - 600, 1000):           # cell 0 bursts
            for k in range(4):
                traces[0, 0, start + 50 * k : start + 50 * k + 10] = 20.0
        for start in range(500, n - 600, 1000):         # cell 1 bursts, offset
            for k in range(4):
                traces[0, 1, start + 50 * k : start + 50 * k + 10] = 20.0
        stats = cpg_summary_stats(traces, dt=0.2)
        assert stats[0, 7] > 0.0, "anti-correlated envelopes should score positive"
        assert stats[0, 3] >= 3, "four spikes per burst expected"

    def test_rejects_wrong_shape(self):
        with pytest.raises(ValueError, match="n_sims, 2, n_steps"):
            cpg_summary_stats(np.zeros((4, 3, 100)))
