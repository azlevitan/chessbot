"""Command-line settings for streaming SE-ResNet training."""

import argparse
import math
from pathlib import Path

import torch


def _floats(text: str) -> list[float]:
    return [float(item) for item in text.split(",")]


def _indices(text: str) -> list[int]:
    values = [int(item) for item in text.split(",")]
    if any(value < 0 for value in values) or len(set(values)) != len(values):
        raise argparse.ArgumentTypeError("indices must be distinct and nonnegative")
    return values


def learning_options(args) -> dict:
    """Non-default opt-in options only, so legacy metadata stays unchanged."""
    options = {}
    if args.value_lambda != 1.0:
        options["value_lambda"] = args.value_lambda
        options["min_outcome_weight"] = args.min_outcome_weight
    if args.source_value_weights is not None and any(w != 1.0 for w in args.source_value_weights):
        options["source_value_weights"] = args.source_value_weights
    if args.priority_alpha > 0:
        options["priority"] = {"alpha": args.priority_alpha, "mix": args.priority_mix,
                               "beta": args.priority_beta,
                               "sources": args.priority_sources or [0]}
    return options


def value_drift(baseline_val, final_val, baseline_selfplay, final_selfplay, tolerance) -> dict:
    """Brier change of the value head on each holdout (Sutton & Barto §16.2)."""
    report = {"tolerance": tolerance}
    for name, before, after in (("human", baseline_val, final_val),
                                ("selfplay", baseline_selfplay, final_selfplay)):
        if before is not None and after is not None:
            report[name] = {"baseline_brier": before["wdl_brier"], "final_brier": after["wdl_brier"],
                            "change": after["wdl_brier"] - before["wdl_brier"]}
    report["alarm"] = any(report[name]["change"] > tolerance
                          for name in ("human", "selfplay") if name in report)
    return report


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--init", type=Path)
    parser.add_argument("--deepen", action="store_true")
    parser.add_argument("--selfplay-val", type=Path)
    parser.add_argument("--intermediate-selfplay", action="store_true")
    parser.add_argument("--compute-seconds", type=float, help="soft trial time limit including setup")
    parser.add_argument("--prefix-steps", nargs="+", type=int, default=[])
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--q-ratio", type=float, default=0.0)
    parser.add_argument("--steps-per-epoch", type=int, default=500)
    parser.add_argument("--val", type=Path)
    parser.add_argument("--val-samples", type=int, default=4096)
    parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log-json", type=Path)
    parser.add_argument("--history-jsonl", type=Path)
    # Opt-in learning-process options (docs/RL_IMPROVEMENTS_PLAN.md); defaults are inert.
    parser.add_argument("--value-lambda", type=float, default=1.0,
                        help="lambda-return WDL targets for self-play rows; 1 = game outcome")
    parser.add_argument("--source-value-weights", type=_floats,
                        help="comma-separated WDL loss multipliers, one per --source")
    parser.add_argument("--priority-alpha", type=float, default=0.0,
                        help="prioritize rows by search surprise; 0 = uniform")
    parser.add_argument("--priority-mix", type=float, default=0.5)
    parser.add_argument("--priority-beta", type=float, default=1.0)
    parser.add_argument("--priority-sources", type=_indices,
                        help="comma-separated --source indices to prioritize (default: first)")
    parser.add_argument("--min-outcome-weight", type=float, default=0.1,
                        help="refuse lambda < 1 runs whose mean outcome weight is lower")
    parser.add_argument("--drift-tolerance", type=float, default=0.01,
                        help="flag a value-head Brier increase above this on either holdout")
    args = parser.parse_args(argv)
    if args.seed >= 2**64:
        parser.error("seed must fit in an unsigned 64-bit integer")
    if (args.intermediate_selfplay or args.compute_seconds is not None) and args.selfplay_val is None:
        parser.error("intermediate or timed trials require --selfplay-val")
    if args.compute_seconds is not None:
        if not math.isfinite(args.compute_seconds) or args.compute_seconds <= 0 or args.prefix_steps:
            parser.error("--compute-seconds must be finite, positive and used without --prefix-steps")
    if args.prefix_steps and (args.selfplay_val is None or
                              any(not 0 < step <= args.steps for step in args.prefix_steps)):
        parser.error("--prefix-steps requires --selfplay-val and steps within the training budget")
    if min(args.steps, args.batch_size, args.steps_per_epoch, args.val_samples) < 1:
        parser.error("steps, batch-size, steps-per-epoch and val-samples must be positive")
    if min(args.warmup_steps, args.seed) < 0:
        parser.error("warmup-steps and seed must be nonnegative")
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("lr must be finite and positive")
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        parser.error("weight-decay must be finite and nonnegative")
    if not 0 <= args.q_ratio <= 1:
        parser.error("q-ratio must be in [0, 1]")
    if not 0 <= args.value_lambda <= 1:
        parser.error("value-lambda must be in [0, 1]")
    if args.source_value_weights is not None and len(args.source_value_weights) != len(args.source):
        parser.error("source-value-weights needs one value per --source")
    if args.source_value_weights is not None and any(
            not math.isfinite(w) or w < 0 for w in args.source_value_weights):
        parser.error("source-value-weights must be finite and nonnegative")
    if not math.isfinite(args.priority_alpha) or args.priority_alpha < 0:
        parser.error("priority-alpha must be finite and nonnegative")
    if not 0 <= args.priority_mix <= 1 or not math.isfinite(args.priority_beta) or args.priority_beta < 0:
        parser.error("priority-mix must be in [0, 1] and priority-beta nonnegative")
    if args.priority_sources is not None and (
            args.priority_alpha == 0 or max(args.priority_sources) >= len(args.source)):
        parser.error("priority-sources needs priority-alpha > 0 and valid source indices")
    for name in ("min_outcome_weight", "drift_tolerance"):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) < 0:
            parser.error(f"{name.replace('_', '-')} must be finite and nonnegative")
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("mps is unavailable on this machine; use --device cpu or auto")
    args.log_json = args.log_json if args.log_json is not None else args.out.with_name("train.json")
    args.history_jsonl = (args.history_jsonl if args.history_jsonl is not None
                          else args.out.with_name("train_history.jsonl"))
    if args.log_json.resolve() == args.out.resolve():
        parser.error("out and log-json must be different paths")
    protected = [args.out, args.log_json]
    protected += [path.with_name(path.name + ".tmp") for path in protected]
    if args.init is not None:
        protected.append(args.init)
    if args.history_jsonl.resolve() in {path.resolve() for path in protected}:
        parser.error("history-jsonl must differ from checkpoints, summary and temporary outputs")
    return args
