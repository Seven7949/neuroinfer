"""Ground-truth recordings for spike-sorting validation.

True sorting accuracy cannot be measured on an ordinary extracellular
recording, because the identity of the neuron that produced each spike is
unknown. Validation therefore relies either on paired juxtacellular recordings,
which exist for very few datasets, or on simulated recordings where the spike
trains are known by construction - the approach taken by SpikeForest
(Magland et al., 2020) and MEArec (Buccino & Einevoll, 2021).

This module wraps SpikeInterface's generator behind a small configuration
object so that a noise sweep is one loop rather than a rewrite.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["SyntheticConfig", "make_ground_truth_recording"]


@dataclass(frozen=True)
class SyntheticConfig:
    """Settings for a synthetic ground-truth recording."""

    duration_s: float = 60.0
    sampling_frequency: float = 30000.0
    num_channels: int = 32
    num_units: int = 12
    noise_level: float = 5.0        # microvolts, standard deviation
    firing_rate: float = 10.0       # Hz, mean across units
    refractory_period_ms: float = 4.0
    seed: int = 0

    def as_dict(self) -> dict:
        """Serialisable record of the synthetic recording settings."""
        return {
            "duration_s": self.duration_s,
            "sampling_frequency": self.sampling_frequency,
            "num_channels": self.num_channels,
            "num_units": self.num_units,
            "noise_level_uv": self.noise_level,
            "firing_rate_hz": self.firing_rate,
            "seed": self.seed,
        }


def make_ground_truth_recording(config: SyntheticConfig | None = None):
    """Generate a paired ``(recording, ground_truth_sorting)``.

    Returns
    -------
    (BaseRecording, BaseSorting)
        A recording and the sorting that generated it. The sorting is the
        reference against which any candidate sorter is scored.
    """
    import spikeinterface.full as si

    cfg = config or SyntheticConfig()
    recording, sorting = si.generate_ground_truth_recording(
        durations=[cfg.duration_s],
        sampling_frequency=cfg.sampling_frequency,
        num_channels=cfg.num_channels,
        num_units=cfg.num_units,
        noise_kwargs={"noise_levels": cfg.noise_level, "strategy": "on_the_fly"},
        generate_sorting_kwargs={
            "firing_rates": cfg.firing_rate,
            "refractory_period_ms": cfg.refractory_period_ms,
        },
        seed=cfg.seed,
    )
    return recording, sorting
