"""Experiment 3: spike-sorting accuracy against ground truth, across noise levels.

Two sorters bundled with SpikeInterface are scored on synthetic recordings whose
spike trains are known by construction, at four noise levels. The same recordings
also drive the quality-metric and curation stages, so the reported unit yield is
traceable to a stated threshold set rather than to a default nobody inspected.

Run:  python experiments/exp3_sorting_benchmark.py
"""

from __future__ import annotations

import json
import shutil
import time
import warnings
import os
import tempfile
from pathlib import Path

warnings.filterwarnings("ignore")

from neuroinfer.sorting import (
    CurationConfig,
    PreprocessConfig,
    SortingPipeline,
    SyntheticConfig,
    compare_to_ground_truth,
    make_ground_truth_recording,
    summarise_quality_metrics,
)

SORTERS = ("spykingcircus2", "tridesclous2")
NOISE_LEVELS = (2.5, 5.0, 10.0, 20.0)   # microvolts
DURATION_S = 60.0
NUM_CHANNELS = 32
NUM_UNITS = 12
SEED = 20261213
RESULTS = Path(__file__).resolve().parents[1] / "results"
# Scratch space for sorter output. Sorters write large intermediate files, so
# this deliberately stays outside the repository; override with NEUROINFER_WORK
# to put it on a faster or larger disk.
WORK = Path(
    os.environ.get("NEUROINFER_WORK")
    or (Path(tempfile.gettempdir()) / "neuroinfer_exp3_runs")
)


def main() -> dict:
    out: dict = {
        "experiment": "exp3_sorting_benchmark",
        "sorters": list(SORTERS),
        "noise_levels_uv": list(NOISE_LEVELS),
        "recording": {
            "duration_s": DURATION_S,
            "num_channels": NUM_CHANNELS,
            "num_units": NUM_UNITS,
            "sampling_frequency": 30000.0,
        },
        "curation_thresholds": CurationConfig().__dict__,
        "seed": SEED,
        "runs": [],
    }

    import spikeinterface
    out["spikeinterface_version"] = spikeinterface.__version__

    for noise in NOISE_LEVELS:
        cfg = SyntheticConfig(
            duration_s=DURATION_S,
            num_channels=NUM_CHANNELS,
            num_units=NUM_UNITS,
            noise_level=noise,
            seed=SEED,
        )
        recording, ground_truth = make_ground_truth_recording(cfg)
        print(f"\n=== noise {noise} uV ===", flush=True)

        for sorter in SORTERS:
            work = WORK / f"noise{noise}_{sorter}"
            shutil.rmtree(work, ignore_errors=True)
            pipeline = SortingPipeline(
                output_dir=work,
                sorter_name=sorter,
                preprocess=PreprocessConfig(),
                curation=CurationConfig(),
            )
            t0 = time.perf_counter()
            run = pipeline.run(recording, recording_info=cfg.as_dict())
            total = time.perf_counter() - t0

            entry: dict = {
                "sorter": sorter,
                "noise_level_uv": noise,
                "n_units_raw": run.n_units_raw,
                "n_units_curated": run.n_units_curated,
                "timings": run.timings,
                "wall_seconds": total,
                "error": run.error,
            }

            if run.error is None and pipeline.sorting is not None:
                scored = compare_to_ground_truth(ground_truth, pipeline.sorting)
                performance = scored.pop("performance_by_unit")
                entry.update(scored)
                entry["accuracy_per_unit"] = performance["accuracy"].to_numpy().tolist()
                entry["quality_summary"] = summarise_quality_metrics(pipeline.quality_metrics)
                print(
                    f"  {sorter}: acc {scored['accuracy_mean']:.3f} "
                    f"prec {scored['precision_mean']:.3f} rec {scored['recall_mean']:.3f} | "
                    f"{run.n_units_raw} units -> {run.n_units_curated} curated | {total:.1f}s",
                    flush=True,
                )
            else:
                print(f"  {sorter}: FAILED {run.error}", flush=True)

            out["runs"].append(entry)
            shutil.rmtree(work, ignore_errors=True)

    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / "exp3_sorting_benchmark.json"
    path.write_text(json.dumps(out, indent=2, default=float))
    print(f"\nwrote {path}", flush=True)
    return out


if __name__ == "__main__":
    main()
