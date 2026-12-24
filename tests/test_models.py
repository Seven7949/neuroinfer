"""Tests for the mechanistic simulators."""

import numpy as np
import pytest

from neuroinfer.features import detect_spikes
from neuroinfer.models.cpg import PARAM_NAMES as CPG_PARAMS
from neuroinfer.models.cpg import PRIOR_BOUNDS as CPG_BOUNDS
from neuroinfer.models.cpg import CPGConfig, CPGSimulator
from neuroinfer.models.hodgkin_huxley import PARAM_NAMES, PRIOR_BOUNDS, HHConfig, HHSimulator

HH_REFERENCE = np.array([[50.0, 5.0, 0.1, 0.07, 1000.0, -60.0, 0.01, -70.0]])
CPG_REFERENCE = np.array([[60.0, 10.0, 0.1, 0.6, 0.2, 2.0, 50.0]])


class TestHodgkinHuxley:
    def test_output_shape_matches_config(self):
        cfg = HHConfig(duration=50.0, dt=0.01)
        trace = HHSimulator(cfg, seed=0).run(HH_REFERENCE)
        assert trace.shape == (1, cfg.n_steps)

    def test_batch_dimension_is_preserved(self):
        theta = np.repeat(HH_REFERENCE, 7, axis=0)
        assert HHSimulator(seed=0).run(theta).shape[0] == 7

    def test_reference_parameters_produce_action_potentials(self):
        trace = HHSimulator(seed=0).run(HH_REFERENCE)
        assert detect_spikes(trace)[0] >= 3
        assert trace.max() > 0.0, "spike should overshoot 0 mV"
        assert trace.min() > -120.0

    def test_voltage_stays_bounded_across_the_prior(self):
        low = np.array([PRIOR_BOUNDS[n][0] for n in PARAM_NAMES])
        high = np.array([PRIOR_BOUNDS[n][1] for n in PARAM_NAMES])
        theta = np.random.default_rng(0).uniform(low, high, size=(64, 8))
        trace = HHSimulator(seed=0).run(theta)
        assert np.isfinite(trace).all()
        assert trace.min() >= -150.0 and trace.max() <= 100.0

    def test_wrong_parameter_count_is_rejected(self):
        with pytest.raises(ValueError, match="expected 8 parameters"):
            HHSimulator().run(np.zeros((2, 5)))

    def test_seed_makes_runs_reproducible(self):
        a = HHSimulator(seed=11).run(HH_REFERENCE)
        b = HHSimulator(seed=11).run(HH_REFERENCE)
        np.testing.assert_allclose(a, b)

    def test_zero_noise_is_deterministic_across_seeds(self):
        theta = HH_REFERENCE.copy()
        theta[0, 6] = 0.0
        a = HHSimulator(seed=1).run(theta)
        b = HHSimulator(seed=2).run(theta)
        np.testing.assert_allclose(a, b)

    def test_rate_functions_are_finite_at_the_removable_singularity(self):
        """alpha_m and alpha_n have 0/0 points that must not produce NaN."""
        v_t = np.array([-60.0])
        for v_offset in (13.0, 15.0):
            v = v_t + v_offset
            a_m, b_m = HHSimulator._rates_m(v, v_t)
            a_n, b_n = HHSimulator._rates_n(v, v_t)
            assert np.isfinite([a_m, b_m, a_n, b_n]).all()


class TestCPG:
    def test_output_shape_has_two_cells(self):
        cfg = CPGConfig(duration=800.0, transient=200.0)
        traces = CPGSimulator(cfg, seed=0).run(CPG_REFERENCE)
        assert traces.ndim == 3 and traces.shape[1] == 2
        expected = cfg.n_steps // cfg.downsample - int(cfg.transient / cfg.dt_stored)
        assert traces.shape[2] == expected

    def test_reference_parameters_produce_an_alternating_rhythm(self):
        from neuroinfer.features import cpg_summary_stats

        sim = CPGSimulator(seed=0)
        traces = sim.run(CPG_REFERENCE)
        features = cpg_summary_stats(traces, dt=sim.config.dt_stored)[0]
        period, spikes_per_burst, phase_lag, alternation = (
            features[0], features[3], features[5], features[7]
        )
        assert 100.0 < period < 2000.0, "burst period outside a plausible range"
        assert spikes_per_burst >= 3
        assert alternation > 0.3, "cells should be anti-correlated"
        assert 0.3 < phase_lag < 0.7, "half-centre bursts should be roughly antiphase"

    def test_both_cells_participate(self):
        traces = CPGSimulator(seed=0).run(CPG_REFERENCE)
        assert detect_spikes(traces[:, 0])[0] > 0
        assert detect_spikes(traces[:, 1])[0] > 0

    def test_voltage_stays_bounded_across_the_prior(self):
        low = np.array([CPG_BOUNDS[n][0] for n in CPG_PARAMS])
        high = np.array([CPG_BOUNDS[n][1] for n in CPG_PARAMS])
        theta = np.random.default_rng(0).uniform(low, high, size=(16, 7))
        traces = CPGSimulator(CPGConfig(duration=800.0, transient=200.0), seed=0).run(theta)
        assert np.isfinite(traces).all()

    def test_wrong_parameter_count_is_rejected(self):
        with pytest.raises(ValueError, match="expected 7 parameters"):
            CPGSimulator().run(np.zeros((2, 4)))
