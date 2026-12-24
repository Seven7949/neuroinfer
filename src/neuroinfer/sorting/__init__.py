"""Spike-sorting pipeline: DANDI/NWB input, sorting, quality metrics, scoring."""

from .dandi_io import (
    DandiAccessError,
    describe_recording,
    list_dandiset_assets,
    load_dandi_recording,
    load_nwb_recording,
)
from .metrics import compare_to_ground_truth, summarise_quality_metrics
from .pipeline import CurationConfig, PreprocessConfig, SortingPipeline, SortingRun
from .synthetic import SyntheticConfig, make_ground_truth_recording

__all__ = [
    "CurationConfig",
    "DandiAccessError",
    "PreprocessConfig",
    "SortingPipeline",
    "SortingRun",
    "SyntheticConfig",
    "compare_to_ground_truth",
    "describe_recording",
    "list_dandiset_assets",
    "load_dandi_recording",
    "load_nwb_recording",
    "make_ground_truth_recording",
    "summarise_quality_metrics",
]
