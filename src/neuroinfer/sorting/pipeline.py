"""A reproducible spike-sorting pipeline.

The pipeline is deliberately explicit about its four stages - preprocess,
sort, analyse, curate - because each stage changes what the final unit count
means, and a yield reported without them is not interpretable.

Every run records the parameters it used and the wall time each stage took, so
the numbers in a results table can be traced back to a configuration.
"""

from __future__ import annotations

import json
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

__all__ = ["CurationConfig", "PreprocessConfig", "SortingPipeline", "SortingRun"]


@dataclass(frozen=True)
class PreprocessConfig:
    """Filtering and referencing applied before sorting."""

    freq_min: float = 300.0       # high-pass corner (Hz)
    freq_max: float = 6000.0      # low-pass corner (Hz)
    common_reference: bool = True
    reference_operator: str = "median"
    save_binary: bool = True      # most sorters require a serialisable input
    n_jobs: int = 1


@dataclass(frozen=True)
class CurationConfig:
    """Thresholds for automatic quality-based curation.

    Defaults follow the conventions in the SpikeInterface documentation and
    the quality-metric review of Hill et al. (2011) / Buccino et al. (2020):
    an ISI-violation ratio below 0.1 and an SNR above 4 are commonly used to
    separate well-isolated units from noise and multi-unit clusters.
    """

    min_snr: float = 4.0
    max_isi_violations_ratio: float = 0.1
    min_firing_rate: float = 0.1          # Hz
    min_presence_ratio: float = 0.8


@dataclass
class SortingRun:
    """Everything produced by one pipeline execution."""

    sorter_name: str
    n_units_raw: int = 0
    n_units_curated: int = 0
    timings: dict[str, float] = field(default_factory=dict)
    recording_info: dict = field(default_factory=dict)
    config: dict = field(default_factory=dict)
    quality_metrics_path: str | None = None
    error: str | None = None

    def as_dict(self) -> dict:
        """Serialisable record of the run, including any recorded error."""
        return asdict(self)

    def save(self, path: str | Path) -> Path:
        """Write the run record to ``path`` as JSON, creating parents."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.as_dict(), indent=2, default=str))
        return path


class SortingPipeline:
    """Preprocess, sort, analyse and curate an extracellular recording.

    Example
    -------
    >>> from neuroinfer.sorting import SyntheticConfig, make_ground_truth_recording
    >>> rec, gt = make_ground_truth_recording(SyntheticConfig(duration_s=20.0))
    >>> pipe = SortingPipeline(output_dir="runs/demo", sorter_name="spykingcircus2")
    >>> run = pipe.run(rec)                                   # doctest: +SKIP
    """

    #: Quality metrics computed for every run.
    METRIC_NAMES = ("snr", "isi_violation", "firing_rate", "presence_ratio", "amplitude_cutoff")

    def __init__(
        self,
        output_dir: str | Path,
        sorter_name: str = "spykingcircus2",
        preprocess: PreprocessConfig | None = None,
        curation: CurationConfig | None = None,
        sorter_params: dict | None = None,
        overwrite: bool = True,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.sorter_name = sorter_name
        self.preprocess_config = preprocess or PreprocessConfig()
        self.curation_config = curation or CurationConfig()
        self.sorter_params = sorter_params or {}
        self.overwrite = overwrite
        self.analyzer = None
        self.sorting = None
        self.quality_metrics = None

    # ------------------------------------------------------------------ #
    def preprocess(self, recording):
        """Band-pass filter, common-reference and (optionally) cache to binary."""
        import spikeinterface.full as si

        cfg = self.preprocess_config
        rec = si.bandpass_filter(recording, freq_min=cfg.freq_min, freq_max=cfg.freq_max)
        if cfg.common_reference:
            rec = si.common_reference(
                rec, reference="global", operator=cfg.reference_operator
            )
        if cfg.save_binary:
            folder = self.output_dir / "preprocessed"
            if folder.exists() and self.overwrite:
                shutil.rmtree(folder)
            rec = rec.save(
                folder=folder, format="binary", n_jobs=cfg.n_jobs, progress_bar=False
            )
        return rec

    def sort(self, recording):
        """Run the configured sorter on a preprocessed recording."""
        import spikeinterface.full as si

        return si.run_sorter(
            self.sorter_name,
            recording,
            folder=str(self.output_dir / f"sorter_{self.sorter_name}"),
            remove_existing_folder=self.overwrite,
            verbose=False,
            **self.sorter_params,
        )

    def analyse(self, sorting, recording):
        """Build a sorting analyzer and compute quality metrics."""
        import spikeinterface.full as si

        analyzer = si.create_sorting_analyzer(sorting, recording, sparse=True)
        analyzer.compute(
            [
                "random_spikes",
                "waveforms",
                "templates",
                "noise_levels",
                "spike_amplitudes",
                "unit_locations",
            ]
        )
        metrics = si.compute_quality_metrics(analyzer, metric_names=list(self.METRIC_NAMES))
        return analyzer, metrics

    def curate(self, metrics):
        """Apply quality thresholds and return the surviving unit ids.

        Metrics that a run could not compute are treated as passing, so a
        missing column never silently removes every unit.
        """
        import pandas as pd

        cfg = self.curation_config
        keep = metrics.index.to_numpy().copy()
        mask = pd.Series(True, index=metrics.index)

        def _apply(column: str, test):
            nonlocal mask
            if column in metrics.columns:
                col = metrics[column]
                mask = mask & (test(col) | col.isna())

        _apply("snr", lambda c: c >= cfg.min_snr)
        _apply("isi_violation_ratio", lambda c: c <= cfg.max_isi_violations_ratio)
        _apply("firing_rate", lambda c: c >= cfg.min_firing_rate)
        _apply("presence_ratio", lambda c: c >= cfg.min_presence_ratio)
        return keep[mask.to_numpy()]

    # ------------------------------------------------------------------ #
    def run(self, recording, recording_info: dict | None = None) -> SortingRun:
        """Execute the full pipeline and return a :class:`SortingRun` record."""
        from .dandi_io import describe_recording

        self.output_dir.mkdir(parents=True, exist_ok=True)
        run = SortingRun(
            sorter_name=self.sorter_name,
            recording_info=recording_info or describe_recording(recording),
            config={
                "preprocess": asdict(self.preprocess_config),
                "curation": asdict(self.curation_config),
                "sorter_params": self.sorter_params,
            },
        )

        try:
            t0 = time.perf_counter()
            rec = self.preprocess(recording)
            run.timings["preprocess_s"] = time.perf_counter() - t0

            t0 = time.perf_counter()
            self.sorting = self.sort(rec)
            run.timings["sort_s"] = time.perf_counter() - t0
            run.n_units_raw = len(self.sorting.unit_ids)

            t0 = time.perf_counter()
            self.analyzer, self.quality_metrics = self.analyse(self.sorting, rec)
            run.timings["analyse_s"] = time.perf_counter() - t0

            kept = self.curate(self.quality_metrics)
            run.n_units_curated = len(kept)

            qm_path = self.output_dir / "quality_metrics.csv"
            self.quality_metrics.to_csv(qm_path)
            run.quality_metrics_path = str(qm_path)
        except Exception as exc:  # noqa: BLE001 - recorded, not raised, so a sweep completes
            run.error = f"{type(exc).__name__}: {exc}"

        run.timings["total_s"] = sum(
            v for k, v in run.timings.items() if k.endswith("_s") and k != "total_s"
        )
        return run
