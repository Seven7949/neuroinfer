"""Scoring a sorting against ground truth, and summarising unit quality."""

from __future__ import annotations

import numpy as np

__all__ = ["compare_to_ground_truth", "summarise_quality_metrics"]


def compare_to_ground_truth(
    ground_truth_sorting,
    tested_sorting,
    match_score: float = 0.5,
    exhaustive_gt: bool = True,
) -> dict:
    """Score a sorting against a known ground truth.

    Agreement is computed per unit pair; a sorted unit matches a ground-truth
    unit when their agreement exceeds ``match_score``. Accuracy, precision and
    recall follow the definitions used in SpikeInterface's comparison module,
    where accuracy is ``TP / (TP + FN + FP)``.

    Returns
    -------
    dict
        Per-unit performance, pooled averages, and the unit-category counts
        (well-detected, false-positive, redundant, overmerged) that distinguish
        a sorter that finds everything from one that merely reports many units.
    """
    import spikeinterface.full as si

    comparison = si.compare_sorter_to_ground_truth(
        ground_truth_sorting,
        tested_sorting,
        match_score=match_score,
        exhaustive_gt=exhaustive_gt,
    )
    performance = comparison.get_performance(method="by_unit")
    categories = {k: int(v) for k, v in dict(comparison.count_units_categories()).items()}

    return {
        "performance_by_unit": performance,
        "accuracy_mean": float(performance["accuracy"].mean()),
        "accuracy_median": float(performance["accuracy"].median()),
        "precision_mean": float(performance["precision"].mean()),
        "recall_mean": float(performance["recall"].mean()),
        "n_ground_truth_units": len(ground_truth_sorting.unit_ids),
        "n_sorted_units": len(tested_sorting.unit_ids),
        "categories": categories,
        "well_detected_fraction": (
            categories.get("num_well_detected", 0) / max(categories.get("num_gt", 1), 1)
        ),
    }


def summarise_quality_metrics(metrics, curation_config=None) -> dict:
    """Reduce a quality-metric table to reportable summary statistics."""
    summary: dict = {"n_units": len(metrics)}
    for column in metrics.columns:
        values = metrics[column].to_numpy(dtype=float)
        finite = values[np.isfinite(values)]
        if finite.size == 0:
            summary[column] = {"median": None, "iqr": None, "n_finite": 0}
            continue
        q25, q50, q75 = np.percentile(finite, [25, 50, 75])
        summary[column] = {
            "median": float(q50),
            "iqr": [float(q25), float(q75)],
            "n_finite": int(finite.size),
        }
    return summary
