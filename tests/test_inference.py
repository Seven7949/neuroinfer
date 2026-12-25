"""Tests for the inference wrappers and posterior diagnostics."""

import numpy as np
import pytest
import torch

from neuroinfer.features import hh_summary_stats
from neuroinfer.inference import (
    build_box_prior,
    evaluate_posterior,
    load_posterior,
    save_posterior,
    simulate_for_sbi,
    train_npe,
)
from neuroinfer.models.hodgkin_huxley import PARAM_NAMES, PRIOR_BOUNDS, HHConfig, HHSimulator

FAST = HHConfig(duration=60.0, stim_end=50.0)


class TestBoxPrior:
    def test_event_shape_matches_bounds(self):
        prior = build_box_prior(PRIOR_BOUNDS, PARAM_NAMES)
        assert prior.event_shape == torch.Size([len(PARAM_NAMES)])

    def test_samples_lie_inside_the_bounds(self):
        prior = build_box_prior(PRIOR_BOUNDS, PARAM_NAMES)
        samples = prior.sample((256,)).numpy()
        for j, name in enumerate(PARAM_NAMES):
            low, high = PRIOR_BOUNDS[name]
            assert samples[:, j].min() >= low and samples[:, j].max() <= high

    def test_degenerate_bounds_are_rejected(self):
        with pytest.raises(ValueError, match="non-positive prior width"):
            build_box_prior({"a": (1.0, 1.0)}, ("a",))

    def test_explicit_ordering_is_respected(self):
        prior = build_box_prior({"a": (0.0, 1.0), "b": (10.0, 20.0)}, ("b", "a"))
        assert float(prior.base_dist.low[0]) == 10.0


class TestSimulateForSbi:
    def test_chunking_does_not_change_the_result(self):
        prior = build_box_prior(PRIOR_BOUNDS, PARAM_NAMES)
        theta = prior.sample((40,))
        a, xa, _ = simulate_for_sbi(
            theta, HHSimulator(FAST, seed=3).run, hh_summary_stats, chunk_size=40, verbose=False
        )
        b, xb, _ = simulate_for_sbi(
            theta, HHSimulator(FAST, seed=3).run, hh_summary_stats, chunk_size=7, verbose=False
        )
        np.testing.assert_allclose(a.numpy(), b.numpy())
        assert xa.shape == xb.shape

    def test_budget_reports_rate_and_validity(self):
        prior = build_box_prior(PRIOR_BOUNDS, PARAM_NAMES)
        _, x, budget = simulate_for_sbi(
            prior.sample((20,)), HHSimulator(FAST, seed=0).run, hh_summary_stats,
            chunk_size=10, verbose=False,
        )
        assert budget.n_simulations == 20
        assert budget.n_valid == x.shape[0]
        assert budget.simulations_per_second > 0

    def test_non_finite_summaries_are_dropped(self):
        def broken_summary(traces):
            stats = hh_summary_stats(traces)
            stats[0, 0] = np.nan
            return stats

        prior = build_box_prior(PRIOR_BOUNDS, PARAM_NAMES)
        theta, x, budget = simulate_for_sbi(
            prior.sample((8,)), HHSimulator(FAST, seed=0).run, broken_summary,
            chunk_size=8, verbose=False,
        )
        assert theta.shape[0] == x.shape[0] == budget.n_valid == 7


@pytest.fixture(scope="module")
def trained():
    """A deliberately tiny posterior: tests wiring, not scientific quality."""
    torch.manual_seed(0)
    prior = build_box_prior(PRIOR_BOUNDS, PARAM_NAMES)
    simulator = HHSimulator(FAST, seed=0)
    theta, x, _ = simulate_for_sbi(
        prior.sample((200,)), simulator.run, hh_summary_stats, chunk_size=100, verbose=False
    )
    posterior, summary = train_npe(prior, theta, x, seed=0, max_num_epochs=5)
    return prior, posterior, summary, theta, x


class TestTrainNpe:
    def test_posterior_samples_have_the_right_shape(self, trained):
        _, posterior, _, _, x = trained
        samples = posterior.sample((32,), x=x[0], show_progress_bars=False)
        assert samples.shape == (32, len(PARAM_NAMES))

    def test_training_summary_is_returned(self, trained):
        _, _, summary, _, _ = trained
        assert "best_validation_loss" in summary

    def test_default_sampler_is_direct(self, trained):
        """The published results used direct sampling; that must stay the default."""
        _, posterior, _, _, _ = trained
        assert type(posterior).__name__ == "DirectPosterior"

    def test_mcmc_sampler_is_selectable_and_matches_the_diagnostics_call(self, trained):
        """``sample_with="mcmc"`` escapes rejection sampling when leakage makes it
        unaffordable, and the result must accept the same ``.sample`` call the
        diagnostics module makes, or nothing downstream can use it."""
        prior, _, _, theta, x = trained
        posterior, _ = train_npe(
            prior, theta, x, seed=0, max_num_epochs=5, sample_with="mcmc"
        )
        assert type(posterior).__name__ == "MCMCPosterior"
        samples = posterior.sample((16,), x=x[0], show_progress_bars=False)
        assert samples.shape == (16, len(PARAM_NAMES))
        assert torch.isfinite(samples).all()

    def test_posterior_round_trips_through_disk(self, trained, tmp_path):
        _, posterior, _, _, x = trained
        path = save_posterior(posterior, tmp_path / "p.pkl")
        reloaded = load_posterior(path)
        torch.manual_seed(1)
        a = reloaded.sample((16,), x=x[0], show_progress_bars=False)
        assert a.shape == (16, len(PARAM_NAMES))


class TestDiagnostics:
    def test_evaluate_posterior_reports_every_diagnostic(self, trained):
        _, posterior, _, theta, x = trained
        result = evaluate_posterior(
            posterior, theta[:4], x[:4], PRIOR_BOUNDS, PARAM_NAMES,
            n_posterior_samples=64, credible_levels=(0.5, 0.9),
        )
        assert set(result) >= {"normalised_error", "shrinkage", "zscore", "coverage"}
        assert len(result["coverage"]["coverage_pooled"]) == 2
        assert len(result["shrinkage"]["shrinkage_median"]) == len(PARAM_NAMES)

    def test_coverage_is_a_probability(self, trained):
        _, posterior, _, theta, x = trained
        result = evaluate_posterior(
            posterior, theta[:4], x[:4], PRIOR_BOUNDS, PARAM_NAMES,
            n_posterior_samples=64, credible_levels=(0.9,),
        )
        assert all(0.0 <= c <= 1.0 for c in result["coverage"]["coverage_pooled"])

    def test_errors_are_normalised_by_the_prior_range(self, trained):
        _, posterior, _, theta, x = trained
        result = evaluate_posterior(
            posterior, theta[:4], x[:4], PRIOR_BOUNDS, PARAM_NAMES, n_posterior_samples=64
        )
        assert 0.0 <= result["normalised_error"]["median_overall"] <= 1.0
        # A posterior that reproduces the prior reports the prior mean, giving an
        # expected normalised error of 1/4 -- not the 1/3 of an independent draw.
        assert result["normalised_error"]["uninformative_baseline"] == pytest.approx(0.25)
