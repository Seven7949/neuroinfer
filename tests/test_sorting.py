"""Tests for the spike-sorting pipeline.

Sorting a recording is slow, so the heavier tests use the shortest recording
that still yields units and are marked ``slow``; run them with
``pytest -m slow``.
"""

import numpy as np
import pandas as pd
import pytest

from neuroinfer.sorting import (
    CurationConfig,
    DandiAccessError,
    PreprocessConfig,
    SortingPipeline,
    SortingRun,
    SyntheticConfig,
    describe_recording,
    load_nwb_recording,
    make_ground_truth_recording,
    summarise_quality_metrics,
)

pytestmark = pytest.mark.filterwarnings("ignore")


@pytest.fixture(scope="module")
def ground_truth():
    return make_ground_truth_recording(
        SyntheticConfig(duration_s=10.0, num_channels=8, num_units=4, seed=7)
    )


class TestSyntheticRecording:
    def test_recording_matches_the_requested_configuration(self, ground_truth):
        recording, sorting = ground_truth
        assert recording.get_num_channels() == 8
        assert recording.get_total_duration() == pytest.approx(10.0, abs=0.1)
        assert len(sorting.unit_ids) == 4

    def test_ground_truth_units_actually_spike(self, ground_truth):
        _, sorting = ground_truth
        counts = [len(sorting.get_unit_spike_train(u)) for u in sorting.unit_ids]
        assert all(c > 0 for c in counts)

    def test_config_serialises_for_provenance(self):
        d = SyntheticConfig(duration_s=5.0).as_dict()
        assert d["duration_s"] == 5.0 and "seed" in d


class TestDescribeRecording:
    def test_reports_the_fields_a_methods_section_needs(self, ground_truth):
        info = describe_recording(ground_truth[0])
        assert info["num_channels"] == 8
        assert info["sampling_frequency_hz"] == pytest.approx(30000.0)
        assert info["duration_s"] == pytest.approx(10.0, abs=0.1)


class TestPreprocessing:
    def test_filtering_removes_the_dc_offset(self, ground_truth, tmp_path):
        recording, _ = ground_truth
        pipeline = SortingPipeline(output_dir=tmp_path / "pp", sorter_name="spykingcircus2")
        filtered = pipeline.preprocess(recording)
        traces = filtered.get_traces(start_frame=0, end_frame=30000)
        assert abs(float(np.mean(traces))) < 1.0

    def test_preprocessed_output_is_serialisable(self, ground_truth, tmp_path):
        """Sorters reject non-serialisable inputs, so this is load-bearing."""
        recording, _ = ground_truth
        pipeline = SortingPipeline(output_dir=tmp_path / "pp2", sorter_name="spykingcircus2")
        assert pipeline.preprocess(recording).check_serializability("json")


class TestCuration:
    def _metrics(self):
        return pd.DataFrame(
            {
                "snr": [10.0, 2.0, 8.0, np.nan],
                "isi_violation_ratio": [0.01, 0.02, 0.5, 0.01],
                "firing_rate": [5.0, 5.0, 5.0, 5.0],
                "presence_ratio": [1.0, 1.0, 1.0, 1.0],
            },
            index=[0, 1, 2, 3],
        )

    def test_low_snr_and_isi_violating_units_are_removed(self, tmp_path):
        pipeline = SortingPipeline(output_dir=tmp_path / "c", curation=CurationConfig())
        kept = pipeline.curate(self._metrics())
        assert set(kept) == {0, 3}, "unit 1 fails SNR, unit 2 fails ISI violations"

    def test_missing_metric_values_do_not_remove_a_unit(self, tmp_path):
        pipeline = SortingPipeline(output_dir=tmp_path / "c2", curation=CurationConfig())
        assert 3 in set(pipeline.curate(self._metrics()))

    def test_absent_metric_column_is_ignored(self, tmp_path):
        metrics = self._metrics().drop(columns=["snr"])
        pipeline = SortingPipeline(output_dir=tmp_path / "c3", curation=CurationConfig())
        assert len(pipeline.curate(metrics)) == 3


class TestQualitySummary:
    def test_reports_median_and_iqr_per_metric(self):
        metrics = pd.DataFrame({"snr": [1.0, 2.0, 3.0, 4.0]})
        summary = summarise_quality_metrics(metrics)
        assert summary["n_units"] == 4
        assert summary["snr"]["median"] == pytest.approx(2.5)
        assert summary["snr"]["n_finite"] == 4

    def test_all_nan_metric_is_reported_as_empty(self):
        summary = summarise_quality_metrics(pd.DataFrame({"snr": [np.nan, np.nan]}))
        assert summary["snr"]["n_finite"] == 0 and summary["snr"]["median"] is None


class TestRunRecord:
    def test_run_serialises_to_json(self, tmp_path):
        run = SortingRun(sorter_name="x", n_units_raw=3, n_units_curated=2)
        path = run.save(tmp_path / "run.json")
        assert path.exists() and "n_units_raw" in path.read_text()

    def test_pipeline_records_the_error_instead_of_raising(self, tmp_path, ground_truth):
        recording, _ = ground_truth
        pipeline = SortingPipeline(
            output_dir=tmp_path / "bad", sorter_name="no_such_sorter_exists"
        )
        run = pipeline.run(recording)
        assert run.error is not None and run.n_units_raw == 0


class TestDandiIo:
    def test_missing_local_file_raises_file_not_found(self):
        with pytest.raises(FileNotFoundError):
            load_nwb_recording("/nonexistent/path/file.nwb")

    def test_unreachable_archive_raises_a_typed_error(self, monkeypatch):
        """Network failure must surface as DandiAccessError, not an HTTP traceback."""
        import neuroinfer.sorting.dandi_io as dio

        class _Boom:
            def __enter__(self):
                raise ConnectionError("connection refused")

            def __exit__(self, *a):
                return False

        monkeypatch.setattr(dio, "DandiAPIClient", lambda *a, **k: _Boom(), raising=False)
        import sys
        import types
        fake = types.ModuleType("dandi.dandiapi")
        fake.DandiAPIClient = lambda *a, **k: _Boom()
        monkeypatch.setitem(sys.modules, "dandi.dandiapi", fake)
        with pytest.raises(DandiAccessError, match="could not reach"):
            dio.list_dandiset_assets("000409")


@pytest.mark.slow
class TestEndToEnd:
    def test_pipeline_sorts_and_scores_against_ground_truth(self, ground_truth, tmp_path):
        from neuroinfer.sorting import compare_to_ground_truth

        recording, truth = ground_truth
        pipeline = SortingPipeline(
            output_dir=tmp_path / "e2e",
            sorter_name="spykingcircus2",
            preprocess=PreprocessConfig(),
        )
        run = pipeline.run(recording)
        assert run.error is None, run.error
        assert run.n_units_raw > 0
        assert run.timings["total_s"] > 0

        scored = compare_to_ground_truth(truth, pipeline.sorting)
        assert 0.0 <= scored["accuracy_mean"] <= 1.0
        assert scored["n_ground_truth_units"] == 4
        assert "num_well_detected" in scored["categories"]
