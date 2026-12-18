"""Run one statically assigned shard with crash-resumable ZIP checkpoints."""

from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
import zipfile

from shards import (BOOK, canonical, digest, expected, load_bundle, output_name, read_results,
                    require, validate_chunk)
from stage_support import flags
import learning


def parity(engine, work, width, threads=1):
    # Compare against the exact CPU path on real Rust-encoded positions.
    proc = subprocess.run([engine, "infer-bench", "--model", "model.onnx", "--ep", "cuda",
                           "--verify-fixed", str(width), "--threads", str(threads)], cwd=work, text=True,
                          stdout=subprocess.PIPE, timeout=300)
    print(proc.stdout, flush=True)
    proc.check_returncode()
    rows = [json.loads(line) for line in proc.stdout.splitlines()]
    validate_parity(rows, width)
    return rows


def validate_parity(rows, width):
    require(isinstance(rows, list) and len(rows) == 9 and all(isinstance(r, dict) for r in rows)
            and rows[0].get("kind") == "session" and rows[0].get("cuda_verified") is True
            and rows[0]["fixed_batch"] == width
            and rows[-1]["kind"] == "summary" and rows[-1]["pass"] is True
            and [r["requested_batch"] for r in rows[1:-1] if r["kind"] == "parity" and r["pass"] is True]
            == [1, 7, 20, 31, 32, 33, 65], "CUDA execution or CPU parity not verified")


def checkpoint(path, work, receipt):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        pending = Path(f.name)
    try:
        with zipfile.ZipFile(pending, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as z:
            z.writestr("receipt.json", canonical(receipt))
            for entry in receipt["chunks"]:
                for suffix in (".bin", ".json"):
                    name = f"chunk_{entry['index']:06}{suffix}"
                    z.write(work / name, name)
        with pending.open("rb") as stream:
            os.fsync(stream.fileno())
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def run_chunk(engine, plan, i, provider, work):
    info = expected(plan, i)
    config = {**plan["selfplay"], "games": info["games"], "seed": info["seed"],
              "resign_threshold": plan["threshold"], "ep": provider}
    binary = work / f"chunk_{i:06}.bin"
    if plan["selfplay"].get("opening_book") is not None:
        config["opening_book"] = str(work / BOOK)
        require(learning.book_digest(str(work / BOOK)) == plan["opening_book_sha256"],
                "self-play opening book differs from the coordinator's")
    cmd = [str(engine), "selfplay", "--model", "model.onnx", "--out", binary.name,
           *flags(config, ("games", "seed", "sims", "parallel", "leaf_batch", "max_plies",
                           "temp_plies", "resign_consecutive", "resign_threshold",
                           "resign_playthrough", "ep", "threads", "infer_batch")),
           *learning.opening_flags(config)]
    start = time.time()
    tic = time.monotonic()
    subprocess.run(cmd, check=True, cwd=work)
    elapsed = time.monotonic() - tic
    data, meta = binary.read_bytes(), binary.with_suffix(".json").read_bytes()
    validate_chunk(plan, i, json.loads(meta), data)
    return {"index": i, "sha256": digest(data), "metadata_sha256": digest(meta),
            "started_unix": start, "seconds": elapsed, "provider": provider,
            "cuda_verified": provider == "cuda"}


def worker(bundle, output, name, engine, ep=None, limit=None):
    engine = engine.resolve(strict=True)
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="chessbot-") as tmp:
        work = Path(tmp)
        plan = load_bundle(bundle, work)
        assigned = [i for i, owner in enumerate(plan["owners"]) if owner == name]
        require(assigned, f"no jobs assigned to {name}")
        provider = ep or (plan["selfplay"]["ep"] if name == "mac" else "cuda")
        path = output / output_name(plan, name)
        require(not path.is_symlink(), "invalid checkpoint link")
        # Local advisory lock. Never run two sessions with the same worker name.
        with path.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            receipt = {"plan_sha256": digest(canonical(plan)), "worker": name, "chunks": []}
            if path.exists():
                receipt = read_results(path, plan, name, work)
            done = {entry["index"] for entry in receipt["chunks"]}
            pending = [i for i in assigned if i not in done]
            print(f"{name} on {provider}: {len(done)}/{len(assigned)} already complete", flush=True)
            if pending and provider == "cuda":
                width = plan["selfplay"].get("infer_batch")
                require(width, "CUDA worker requires a fixed infer_batch in the job")
                parity(engine, work, width)
            if limit is not None:
                require(limit > 0, "limit must be positive")
                pending = pending[:limit]
            for i in pending:
                print(f"{name}: starting chunk {i}", flush=True)
                entry = run_chunk(engine, plan, i, provider, work)
                receipt["chunks"].append(entry)
                checkpoint(path, work, receipt)
                print(f"{name}: saved {len(receipt['chunks'])}/{len(assigned)} "
                      f"({entry['seconds']:.1f}s last chunk) in {path}", flush=True)
            return path
