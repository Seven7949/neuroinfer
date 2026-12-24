"""neuroinfer: simulation-based inference and spike sorting for neurophysiology.

Two pipelines sharing one set of conventions:

``neuroinfer.models`` / ``neuroinfer.inference``
    Batched Hodgkin-Huxley and half-centre CPG simulators with neural posterior
    estimation and the posterior diagnostics needed to decide whether the
    resulting posterior can be trusted.

``neuroinfer.sorting``
    A reproducible spike-sorting pipeline that reads NWB files from the DANDI
    Archive (or synthetic ground-truth recordings), sorts, computes quality
    metrics, and scores the result.
"""

__version__ = "0.1.0"

__all__ = ["__version__", "features", "inference", "models", "sorting"]
