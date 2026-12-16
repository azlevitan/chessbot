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
    sampler = WeightedSourceSampler(ranges, [s["weight"] for s in sources],
                                    args.steps * args.batch_size, args.seed,
                                    track_draws=args.selfplay_val is not None,
                                    prefixes=[s * args.batch_size for s in args.prefix_steps])
    loader = make_loader(dataset, args.batch_size, sampler=sampler)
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
    })
    try:
        result = train_steps(model, loader, steps=args.steps, device=device, lr=args.lr,
                             weight_decay=args.weight_decay, warmup_steps=args.warmup_steps,
                             steps_per_epoch=args.steps_per_epoch, q_ratio=args.q_ratio,
                             val_loader=val_loader, train_probe_loader=probe_loader,
                             on_record=history.record, replay_loader=replay_loader)
        if replay_loader is not None:
            result["draw_counts"] = sampler.draw_counts
            result["blocks"] = len(model.trunk)
            result["draw_hashes"] = sampler.draw_hashes
            result["selfplay_val_path"] = str(args.selfplay_val)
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
