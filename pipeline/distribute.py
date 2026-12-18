#!/usr/bin/env python3
"""Split the next self-play stage among independent machines. Only collect --apply publishes."""

from __future__ import annotations

import argparse
import copy
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import zipfile

from config import normalize_config
from loop import validate_state
from loop_lock import LoopLockError, run_lock
from run_layout import (ENGINE_BIN, generation_dir, read_json, read_run_json,
                        write_json_atomic, write_run_json)
from shard_worker import worker
import learning
from shards import (BOOK, WORKERS, canonical, digest, make_plan, model_path, output_name,
                    read_results, require)


def fresh(run):
    state = read_run_json(run)
    validate_state(state)
    target = generation_dir(run, state["current_gen"])
    require(not target.exists() and not target.is_symlink(), f"{target} already exists")
    require(not (run / "run.json").is_symlink() and not os.path.lexists(run / "run.json.tmp"),
            "unexpected run.json link or pending update")
    return state, target


def prepare(run, job, workers, *, gen6=False):
    run, job = run.resolve(), job.resolve()
    require(run != job and run not in job.parents, "use a new directory outside the run")
    with run_lock(run):
        state, _ = fresh(run)
        plan = make_plan(run, state, workers)
        if gen6:
            from gen6 import champion
            champion(run, state)
            plan["comparison"] = "gen6"
        require(set(workers) <= {"mac"} or plan["selfplay"].get("infer_batch"),
                "remote GPU workers require fixed inference batches")
        job.mkdir(parents=True, exist_ok=False)
        with zipfile.ZipFile(job / "job.zip", "x") as z:
            z.writestr("plan.json", canonical(plan))
            z.write(model_path(run, state), "model.onnx")
            if "opening_book_sha256" in plan:
                z.write(learning.book_path(state["config"]["selfplay"]["opening_book"]), BOOK)
        write_json_atomic(job / "plan.json", plan)
    print(f"Generation {plan['generation']} from incumbent {plan['incumbent']}. "
          f"Keep {job / 'job.zip'} private.")
    for name in dict.fromkeys(workers):
        print(f"{name}: {plan['owners'].count(name)} chunks -> {output_name(plan, name)}")
    return plan


def with_weight(state, weight):
    proposed = copy.deepcopy(state)
    cfg = proposed["config"]
    schedule = normalize_config(cfg)["window"]["supervised_weight"]
    idx = state["current_gen"] - 1
    if weight is not None:
        require(0 <= weight <= 1, "supervised weight must be in [0,1]")
        # Preserve the fallback for later generations even on a short schedule.
        while len(schedule) <= idx + 1:
            schedule.append(schedule[-1])
        schedule[idx] = weight
        cfg.setdefault("window", {})["supervised_weight"] = schedule
        validate_state(proposed)
    print(f"Generation {idx + 1} supervised sample weight: {schedule[min(idx, len(schedule)-1)]}")
    return proposed


def collect(run, job, apply=False, fill_local=False, weight=None):
    run, job = run.resolve(), job.resolve()
    plan = read_json(job / "plan.json")
    with run_lock(run):
        state, target = fresh(run)
        expected = make_plan(run, state, plan["workers"])
        if plan.get("comparison") == "gen6":
            from gen6 import champion
            champion(run, state)
            expected["comparison"] = "gen6"
            require(weight == .5 and not fill_local, "Gen 6 needs --supervised-weight 0.5 and no local fill")
        require(canonical(expected) == canonical(plan),
                "run, model, source revision or plan changed since preparation")
        proposed = with_weight(state, weight)
        model = str(model_path(run, state))
        # Stage all files on the destination volume. Never unpack arbitrary ZIP paths.
        with tempfile.TemporaryDirectory(dir=target.parent, prefix=".collect-") as tmp:
            candidate = Path(tmp) / target.name
            dest = candidate / "selfplay"
            dest.mkdir(parents=True)
            receipts, present = [], set()
            for name in dict.fromkeys(plan["workers"]):
                path = job / output_name(plan, name)
                if not path.exists():
                    continue
                receipt = read_results(path, plan, name, dest)
                receipts.append(receipt)
                for entry in receipt["chunks"]:
                    idx = entry["index"]
                    present.add(idx)
                    sidecar = dest / f"chunk_{idx:06}.json"
                    info = read_json(sidecar)
                    info.update(model=model, distributed_worker=name, model_sha256=plan["model_sha256"])
                    write_json_atomic(sidecar, info)
                    entry["imported_metadata_sha256"] = digest(sidecar.read_bytes())
                print(f"{name}: validated {len(receipt['chunks'])} chunks")
            missing = sorted(set(range(len(plan["owners"]))) - present)
            print(f"Verified {len(present)}/{len(plan['owners'])} chunks. Missing: {missing}")
            if not apply:
                print("Preview only. No run data changed.")
                return missing
            require(present, "no valid results found")
            require(not missing or fill_local, "missing results, wait or explicitly use --fill-local")
            write_json_atomic(dest / ".inputs.json",
                              {"model": model, "resign_threshold": state["resign_threshold"],
                               **learning.opening_expected(plan["selfplay"], plan.get("opening_book_sha256"))})
            write_json_atomic(candidate / "distributed.json",
                              {"plan": plan, "workers": receipts, "local_fill": missing,
                               "collected_unix": time.time()})
            before = (run / "run.json").read_bytes()
            backup = job / "run-before.json"
            if backup.exists():
                require(backup.read_bytes() == before, "different backup already present")
            else:
                with backup.open("xb") as stream:
                    stream.write(before)
                    stream.flush()
                    os.fsync(stream.fileno())
            require(read_run_json(run) == state and not target.exists(), "run changed during import")
            # Publish the selected weight first. A crash leaves either no chunks
            # or an entire validated set. Restore state on rename failure.
            if proposed != state:
                write_run_json(run, proposed)
            try:
                candidate.rename(target)
            except BaseException:
                if proposed != state and not target.exists():
                    write_run_json(run, state)
                raise
        print(f"Imported. For candidate comparisons run experiment.py plan before loop.py. "
              f"For ordinary training resume loop.py --until-gen {state['current_gen']}.")
        return missing


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(dest="mode", required=True)
    prepare_cli = modes.add_parser("prepare")
    prepare_cli.add_argument("--gen6", action="store_true", help="verify D and require the budget comparison")
    prepare_cli.add_argument("--workers", nargs="+", choices=WORKERS, required=True)
    collect_cli = modes.add_parser("collect")
    for sub in (prepare_cli, collect_cli):
        sub.add_argument("--run", type=Path, required=True)
        sub.add_argument("--job", type=Path, required=True)
    collect_cli.add_argument("--apply", action="store_true")
    collect_cli.add_argument("--fill-local", action="store_true")
    collect_cli.add_argument("--supervised-weight", type=float)
    work = modes.add_parser("worker")
    work.add_argument("--bundle", required=True, type=Path)
    work.add_argument("--out", required=True, type=Path)
    work.add_argument("--worker", choices=WORKERS, required=True)
    work.add_argument("--ep", choices=("cpu", "cuda", "coreml"))
    work.add_argument("--engine", type=Path, default=ENGINE_BIN)
    work.add_argument("--limit", type=int)
    args = cli.parse_args(argv)
    try:
        if args.mode == "prepare":
            prepare(args.run, args.job, args.workers, gen6=args.gen6)
        elif args.mode == "worker":
            worker(args.bundle, args.out, args.worker, args.engine, args.ep, args.limit)
        else:
            collect(args.run, args.job, args.apply, args.fill_local, args.supervised_weight)
    except (ValueError, OSError, KeyError, TypeError, zipfile.BadZipFile, LoopLockError,
            subprocess.SubprocessError) as error:
        print(f"{args.mode} failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
