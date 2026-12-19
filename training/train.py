"""Task 6.4 CLI: stream Rust chunks into the SE-ResNet with bounded memory."""

from __future__ import annotations

import json
import math
from pathlib import Path
import resource
import sys
import time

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
from train_options import learning_options, parse_args, value_drift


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


def main(argv=None) -> dict:
    args = parse_args(argv)
    started = time.perf_counter()
    deadline = started + args.compute_seconds if args.compute_seconds is not None else None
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
                                    draw_batch=args.batch_size if deadline is not None else 4096,
                                    row_probabilities=row_probabilities)
    loader = make_loader(train_data, args.batch_size, sampler=sampler)
    metadata_extra = dict(options)
    if outcome_weight is not None:
        metadata_extra["outcome_weight"] = outcome_weight
    if priority_summary is not None:
        metadata_extra["priority_summary"] = priority_summary
    if args.intermediate_selfplay or deadline is not None:
        metadata_extra.update(intermediate_selfplay=True, setup_seconds=time.perf_counter() - started)
    if deadline is not None:
        metadata_extra.update(compute_seconds=args.compute_seconds, step_limit=args.steps)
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
        if "setup_seconds" in metadata_extra:
            record["elapsed_seconds"] = time.perf_counter() - started
        history.record(record)
    try:
        result = train_steps(model, loader, steps=args.steps, device=device, lr=args.lr,
                             weight_decay=args.weight_decay, warmup_steps=args.warmup_steps,
                             steps_per_epoch=args.steps_per_epoch, q_ratio=args.q_ratio,
                             val_loader=val_loader, train_probe_loader=probe_loader,
                             on_record=on_record, replay_loader=replay_loader,
                             intermediate_selfplay=args.intermediate_selfplay, deadline=deadline)
        if "setup_seconds" in metadata_extra:
            result["elapsed_seconds"] = time.perf_counter() - started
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
        history.write("complete", steps=result["steps"] if deadline is not None else args.steps, summary_file=summary_file)
    except BaseException as error:
        try:
            history.failed(error)
        except (OSError, ValueError):
            pass  # Disk/logging failure must preserve the original exception.
        raise
    return result


if __name__ == "__main__":
    main()
