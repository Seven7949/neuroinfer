"""Command-line interface for neuroinfer.

Three subcommands mirror the library's three jobs::

    neuroinfer infer-hh   --budget 10000 --output runs/hh
    neuroinfer infer-cpg  --budget 10000 --output runs/cpg
    neuroinfer sort       --sorter spykingcircus2 --nwb session.nwb --output runs/sort

Every subcommand writes a JSON summary next to its outputs, so a run can be
reconstructed from the record rather than from shell history.
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")


def _infer(model: str, args) -> int:
    import torch

    from neuroinfer.inference import (
        build_box_prior,
        evaluate_posterior,
        save_posterior,
        simulate_for_sbi,
        train_npe,
    )

    if model == "hh":
        from neuroinfer.features import hh_summary_stats as summarise_raw
        from neuroinfer.models.hodgkin_huxley import (
            PARAM_NAMES,
            PRIOR_BOUNDS,
            HHSimulator,
        )

        simulator = HHSimulator(seed=args.seed)
        summarise = summarise_raw
        chunk = 1000
    else:
        from neuroinfer.features import cpg_summary_stats
        from neuroinfer.models.cpg import PARAM_NAMES, PRIOR_BOUNDS, CPGConfig, CPGSimulator

        config = CPGConfig()
        simulator = CPGSimulator(config=config, seed=args.seed)

        def summarise(traces):
            """Summarise CPG traces at the stored (downsampled) time step."""
            return cpg_summary_stats(traces, dt=config.dt_stored)

        chunk = 250

    torch.manual_seed(args.seed)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    prior = build_box_prior(PRIOR_BOUNDS, PARAM_NAMES)
    print(f"simulating {args.budget} {model.upper()} runs ...", flush=True)
    theta, x, budget = simulate_for_sbi(
        prior.sample((args.budget,)), simulator.run, summarise, chunk_size=chunk, verbose=True
    )
    posterior, summary = train_npe(prior, theta, x, seed=args.seed)
    save_posterior(posterior, output / "posterior.pkl")

    record = {
        "model": model,
        "budget": args.budget,
        "seed": args.seed,
        "simulation": budget.as_dict(),
        "best_validation_log_prob": summary["best_validation_loss"][-1],
        "parameter_names": list(PARAM_NAMES),
    }

    if args.evaluate > 0:
        print(f"evaluating on {args.evaluate} held-out cases ...", flush=True)
        theta_test, x_test, _ = simulate_for_sbi(
            prior.sample((args.evaluate,)), simulator.run, summarise,
            chunk_size=chunk, verbose=False,
        )
        evaluation = evaluate_posterior(
            posterior, theta_test, x_test, PRIOR_BOUNDS, PARAM_NAMES, args.posterior_samples
        )
        record["normalised_error_median"] = evaluation["normalised_error"]["median_overall"]
        record["coverage_levels"] = evaluation["coverage"]["credible_levels"]
        record["coverage_pooled"] = evaluation["coverage"]["coverage_pooled"]
        record["shrinkage_median"] = evaluation["shrinkage"]["shrinkage_median"]

    (output / "summary.json").write_text(json.dumps(record, indent=2, default=float))
    print(json.dumps(record, indent=2, default=float))
    return 0


def _sort(args) -> int:
    from neuroinfer.sorting import (
        CurationConfig,
        PreprocessConfig,
        SortingPipeline,
        SyntheticConfig,
        compare_to_ground_truth,
        load_dandi_recording,
        load_nwb_recording,
        make_ground_truth_recording,
    )

    ground_truth = None
    if args.nwb:
        recording = load_nwb_recording(args.nwb)
    elif args.dandiset:
        if not args.asset:
            print("error: --asset is required with --dandiset")
            return 2
        recording = load_dandi_recording(args.dandiset, args.asset, stream=not args.download)
    else:
        recording, ground_truth = make_ground_truth_recording(
            SyntheticConfig(duration_s=args.duration, noise_level=args.noise, seed=args.seed)
        )

    pipeline = SortingPipeline(
        output_dir=args.output,
        sorter_name=args.sorter,
        preprocess=PreprocessConfig(freq_min=args.freq_min, freq_max=args.freq_max),
        curation=CurationConfig(min_snr=args.min_snr),
    )
    run = pipeline.run(recording)
    record = run.as_dict()

    if ground_truth is not None and run.error is None:
        scored = compare_to_ground_truth(ground_truth, pipeline.sorting)
        scored.pop("performance_by_unit")
        record["ground_truth_comparison"] = scored

    run_path = Path(args.output) / "run.json"
    run_path.parent.mkdir(parents=True, exist_ok=True)
    run_path.write_text(json.dumps(record, indent=2, default=float))
    print(json.dumps(record, indent=2, default=float))
    return 1 if run.error else 0


def main(argv: list[str] | None = None) -> int:
    """Entry point for the ``neuroinfer`` command. Returns a process exit code."""
    parser = argparse.ArgumentParser(
        prog="neuroinfer",
        description="Simulation-based inference and spike sorting for neurophysiology.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    for name, help_text in (("infer-hh", "Hodgkin-Huxley"), ("infer-cpg", "half-centre CPG")):
        p = sub.add_parser(name, help=f"Train a posterior for the {help_text} model")
        p.add_argument("--budget", type=int, default=10_000, help="number of simulations")
        p.add_argument("--output", default=f"runs/{name}", help="output directory")
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--evaluate", type=int, default=100,
                       help="held-out test cases (0 to skip)")
        p.add_argument("--posterior-samples", type=int, default=1000)

    p = sub.add_parser("sort", help="Run the spike-sorting pipeline")
    p.add_argument("--sorter", default="spykingcircus2")
    p.add_argument("--output", default="runs/sort")
    p.add_argument("--nwb", help="path to a local NWB file")
    p.add_argument("--dandiset", help="DANDI Dandiset id, e.g. 000409")
    p.add_argument("--asset", help="asset path inside the Dandiset")
    p.add_argument("--download", action="store_true",
                   help="download the asset instead of streaming it")
    p.add_argument("--duration", type=float, default=60.0,
                   help="synthetic recording duration when no input is given")
    p.add_argument("--noise", type=float, default=5.0, help="synthetic noise level (uV)")
    p.add_argument("--freq-min", type=float, default=300.0)
    p.add_argument("--freq-max", type=float, default=6000.0)
    p.add_argument("--min-snr", type=float, default=4.0)
    p.add_argument("--seed", type=int, default=0)

    args = parser.parse_args(argv)
    if args.command == "infer-hh":
        return _infer("hh", args)
    if args.command == "infer-cpg":
        return _infer("cpg", args)
    return _sort(args)


if __name__ == "__main__":
    raise SystemExit(main())
