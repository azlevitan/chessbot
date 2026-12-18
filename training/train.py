"""Task 6.4 CLI: stream Rust chunks into the SE-ResNet with bounded memory."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import resource
import sys

import torch

from checkpoint import deepen, load_checkpoint, save_checkpoint
from data.chunk_dataset import ChunkDataset, list_complete_chunks, read_sidecar
from data.replay_buffer import make_loader
from data.sampler import WeightedSourceSampler
from data.targets import TrainingTargets
from device import default_device
from models.net import ChessNet
from train_history import TrainingHistory, fixed_loader, train_probe, validation_indices
from train_loop import train_steps


def source_paths(text: str) -> list[Path]:
    paths = []
    for item in text.split(","):
        if not item:
            raise ValueError("source paths must not be empty")
        path = Path(item)
        paths.extend(list_complete_chunks(path) if path.is_dir() else [path])
    return paths


def build_sources(specs: list[str]) -> tuple[ChunkDataset, list[tuple[int, int]], list[dict]]:
    paths, ranges, sources = [], [], []
    offset = 0
    for spec in specs:
        text, separator, suffix = spec.rpartition(":")
        try:
            weight = float(suffix) if separator else 1.0
        except ValueError:
            text, weight = spec, 1.0
        if not separator:
            text = spec
        if not math.isfinite(weight) or weight < 0:
            raise ValueError("source weights must be finite and nonnegative")
        chunks = source_paths(text)
        count = sum(read_sidecar(path)["samples"] for path in chunks)
        ranges.append((offset, offset + count))
        sources.append({"paths": [str(path) for path in chunks], "weight": weight, "samples": count})
        paths.extend(chunks)
        offset += count
    return ChunkDataset(paths), ranges, sources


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


def main(argv=None) -> dict:
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    dataset, ranges, sources = build_sources(args.source)
    options = learning_options(args)
    val_loader, val_paths, val_count = None, [], 0
    if args.val is not None:
        val_paths = source_paths(str(args.val))
        validation = ChunkDataset(val_paths)
        if not len(validation):
            raise ValueError("validation requires at least one complete, nonempty chunk")
        indices = validation_indices(len(validation), args.val_samples)
        val_loader = fixed_loader(validation, indices, args.batch_size, args.seed)
        val_count = len(indices)
    protected = [Path(path) for source in sources for path in source["paths"]] + val_paths
    if args.selfplay_val is not None:
        if any(args.selfplay_val.samefile(p) for p in protected):
            raise ValueError("self-play holdout overlaps training or validation")
        protected.append(args.selfplay_val)
    protected += [path.with_suffix(".json") for path in protected]
    if args.history_jsonl.resolve() in {path.resolve() for path in protected}:
        raise ValueError("history-jsonl must differ from source chunks and sidecars")
    probe_loader, probe_count = train_probe(dataset, ranges, sources, args.val_samples,
                                           args.batch_size, args.seed)
    model = load_checkpoint(args.init) if args.init is not None else ChessNet()
    replay_loader = None
    if args.selfplay_val is not None:
        replay = ChunkDataset([args.selfplay_val])
        replay_loader = fixed_loader(replay, validation_indices(len(replay), args.val_samples),
                                     args.batch_size, args.seed)
    if args.deepen:
        if args.init is None or val_loader is None:
            raise ValueError("--deepen requires --init and --val")
        with torch.no_grad():
            planes = next(iter(val_loader))["planes"][:32]
            reference = model(planes)
            deepen(model)
            if not all(torch.equal(x, y) for x, y in zip(reference, model(planes))):
                raise ValueError("depth expansion changed initial predictions")
    device = default_device() if args.device == "auto" else torch.device(args.device)
    row_probabilities, importance, priority_summary = {}, {}, None
    if "priority" in options:
        from priorities import prioritize
        row_probabilities, importance, priority_summary = prioritize(
            model, dataset, ranges, options["priority"]["sources"], device,
            alpha=args.priority_alpha, mix=args.priority_mix, beta=args.priority_beta, batch_size=args.batch_size)
        print(f"priorities scored in {priority_summary['seconds']:.1f}s", flush=True)
    outcome_weight = (1 - args.q_ratio if "selfplay" in dataset.kinds else None)
    train_data = dataset
    if options:
        train_data = TrainingTargets(dataset, ranges, value_lambda=args.value_lambda,
                                     source_value_weights=args.source_value_weights,
                                     importance=importance)
        outcome_weight = train_data.outcome_weight(args.q_ratio)
        if args.value_lambda < 1 and outcome_weight is not None and outcome_weight < args.min_outcome_weight:
            raise ValueError(f"mean outcome weight {outcome_weight:.3f} is below "
                             f"--min-outcome-weight {args.min_outcome_weight}; raise value-lambda")
    sampler = WeightedSourceSampler(ranges, [s["weight"] for s in sources],
                                    args.steps * args.batch_size, args.seed,
                                    track_draws=args.selfplay_val is not None,
                                    prefixes=[s * args.batch_size for s in args.prefix_steps],
                                    row_probabilities=row_probabilities)
    loader = make_loader(train_data, args.batch_size, sampler=sampler)
    metadata_extra = dict(options)
    if outcome_weight is not None:
        metadata_extra["outcome_weight"] = outcome_weight
    if priority_summary is not None:
        metadata_extra["priority_summary"] = priority_summary
    history = TrainingHistory(args.history_jsonl, {
        "blocks": len(model.trunk), "sampler": "independent-streams-v1",
        "seed": args.seed, "device": str(device), "steps": args.steps,
        "batch_size": args.batch_size, "q_ratio": args.q_ratio, "lr": args.lr,
        "weight_decay": args.weight_decay, "warmup_steps": args.warmup_steps,
        "steps_per_epoch": args.steps_per_epoch, "sources": sources,
        "working_directory": str(Path.cwd()),
        "init_checkpoint": str(args.init.resolve()) if args.init is not None else None,
        "selfplay_validation": str(args.selfplay_val) if replay_loader is not None else None,
        "train_probe": {"sampling": "fixed_source_weighted_draws", "samples": probe_count,
                        "seed": args.seed, "q_ratio": 0.0},
        "validation": {"paths": [str(path) for path in val_paths],
                       "sampling": "evenly_spaced", "samples": val_count, "q_ratio": 0.0},
        **metadata_extra,
    })
    baseline = {}

    def on_record(record):
        if record.get("phase") == "baseline":
            baseline["val"] = record.get("val")
        history.record(record)
    try:
        result = train_steps(model, loader, steps=args.steps, device=device, lr=args.lr,
                             weight_decay=args.weight_decay, warmup_steps=args.warmup_steps,
                             steps_per_epoch=args.steps_per_epoch, q_ratio=args.q_ratio,
                             val_loader=val_loader, train_probe_loader=probe_loader,
                             on_record=on_record, replay_loader=replay_loader)
        baseline_selfplay = result.get("baseline_selfplay_val")
        if replay_loader is not None:
            result["draw_counts"] = sampler.draw_counts
            result["blocks"] = len(model.trunk)
            result["draw_hashes"] = sampler.draw_hashes
            result["selfplay_val_path"] = str(args.selfplay_val)
            result["selfplay_val_baseline"] = baseline_selfplay
        result["value_drift"] = value_drift(baseline.get("val"), result.get("val"), baseline_selfplay,
                                            result.get("selfplay_val"), args.drift_tolerance)
        if result["value_drift"]["alarm"]:
            print(f"WARNING: value-head drift above {args.drift_tolerance} Brier: "
                  f"{json.dumps(result['value_drift'])}", flush=True)
        result.update(metadata_extra)
        result.update(sources=sources, attempt_id=history.attempt_id,
                      history_file=str(args.history_jsonl.resolve()))
        args.out.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.out.with_name(args.out.name + ".tmp")
        save_checkpoint(model, temporary)
        temporary.replace(args.out)
        if replay_loader is not None:
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            result["peak_rss_bytes"] = int(rss) * (1 if sys.platform == "darwin" else 1024)
        log_path = args.log_json
        log_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = log_path.with_name(log_path.name + ".tmp")
        temporary.write_text(json.dumps(result, allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(log_path)
        # A trial directory moves as a unit, first to its final name and
        # possibly again when selected. Keep sibling links portable.
        summary_file = str(log_path.resolve())
        if replay_loader is not None and log_path.resolve().parent == args.history_jsonl.resolve().parent:
            summary_file = log_path.name
        history.write("complete", steps=args.steps, summary_file=summary_file)
    except BaseException as error:
        try:
            history.failed(error)
        except (OSError, ValueError):
            pass  # Disk/logging failure must preserve the original exception.
        raise
    return result


if __name__ == "__main__":
    main()
