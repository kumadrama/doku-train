"""Local prepared-input verification entry point."""

import argparse
from pathlib import Path

from .comm import timing
from .comm.config_contract import load_config
from .comm.training_pipeline import run


def main(expected_model_type=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--prepared")
    parser.add_argument("--local-root")
    parser.add_argument("--output", required=True)
    parser.add_argument("--resume")
    parser.add_argument("--evaluate-checkpoint")
    parser.add_argument("--split", choices=["validation", "test"], default="test")
    parser.add_argument(
        "--profile",
        action="store_true",
        help="Write opt-in per-stage timing summary/jsonl outside the sealed output directory.",
    )
    parser.add_argument(
        "--profile-dir",
        help="Directory for opt-in timing output (defaults to <output>.timing; implies --profile).",
    )
    parser.add_argument(
        "--print-timing",
        action="store_true",
        help="Print DOKU_TIMING JSON lines to stdout (implies --profile).",
    )
    args = parser.parse_args()
    config = load_config(args.config, prepared=bool(args.prepared))
    if expected_model_type and config.get("model_type") != expected_model_type:
        parser.error("This entry requires model_type=" + expected_model_type)
    enable_profile = bool(args.profile or args.profile_dir or args.print_timing)
    profiling_cfg = (
        {"profiling": {"enabled": True, "print_logs": bool(args.print_timing)}}
        if enable_profile
        else {}
    )
    output_path = Path(args.output)
    timing_root = (
        Path(args.profile_dir)
        if args.profile_dir
        else output_path.with_name(output_path.name + ".timing")
    )
    if args.evaluate_checkpoint:
        from .comm.training_pipeline import evaluate_checkpoint

        if not args.prepared or args.resume:
            parser.error("Evaluation requires --prepared and does not accept --resume")
        with timing.session(profiling_cfg, timing_root, "evaluate"):
            evaluate_checkpoint(
                config, args.prepared, args.evaluate_checkpoint, args.output, args.split
            )
    elif args.prepared:
        with timing.session(profiling_cfg, timing_root, "train"):
            run(config, args.prepared, args.output, args.resume)
    else:
        from .experiment import execute

        if args.resume:
            parser.error("Manifest entry requires frozen prepared input for resume; use --prepared")
        with timing.session(profiling_cfg, timing_root, "experiment"):
            execute(
                config, args.output, local_root=Path(args.local_root) if args.local_root else None
            )


if __name__ == "__main__":
    main()
