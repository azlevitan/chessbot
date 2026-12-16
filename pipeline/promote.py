"""Prepare, play, preview or import a private GPU promotion. Only loop.py decides."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import candidates
from config import normalize_config
from elite import sha
from loop import validate_state
from loop_lock import LoopLockError, run_lock
from promotion import A, B, check_cache, make_job, replay, validate_job
from promotion_worker import worker
from run_layout import ENGINE_BIN, generation_dir, read_json, read_run_json, write_json_atomic
from shards import canonical, require, verify_import


def inputs(run, job):
    state = read_run_json(run)
    validate_state(state)
    gen, best = state["current_gen"], state["best_gen"]
    target = generation_dir(run, gen)
    require(not job.is_relative_to(run), "keep the job outside the run")
    require(state["stage"] == "selfplay" and best < gen and not any(
        (target/p).exists() for p in (*candidates.FILES, "decision.json", "generation.json")),
        "expected a selected comparison before loop.py")
    selection = candidates.verified_selection(run, target, state)
    files = {A: Path(selection["work"]) / selection["candidate"] / "model.onnx",
             B: generation_dir(run, best) / "model.onnx"}
    cfg = normalize_config(state["config"])
    verify_import(target, files[B], cfg, gen)
    plan = make_job(cfg, gen, best, selection, sha(files[B]), read_json(target/"distributed.json"))
    validate_job(plan)
    return target, plan, files


def prepare(run, job):
    run, job = run.resolve(), job.resolve()
    with run_lock(run):
        target, plan, files = inputs(run, job)
        require(not any((target/p).exists() for p in ("remote.json", "match", "anchors")),
                "promotion already started")
        require(not job.exists(), "use a fresh promotion directory")
        job.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=job.parent) as tmp:
            bundle = Path(tmp) / "bundle"
            bundle.mkdir()
            for name, source in files.items():
                shutil.copyfile(source, bundle/name)
                require(sha(bundle/name) == plan["models"][name], "changed model copy")
            write_json_atomic(bundle/"promotion.json", plan)
            bundle.rename(job)
    print(f"Private job ready in {job}. Worker revision {plan['revision']}")
    return plan


def publish(target, result, reports, missing):
    # Stage everything on the run volume. The receipt binds the two independent
    # directory renames, including a hard crash between them.
    with tempfile.TemporaryDirectory(dir=target) as tmp:
        stage = Path(tmp)
        for name, report in reports.items():
            if Path(name).parent.name in missing:
                write_json_atomic(stage/name, report)
        if not (target/"remote.json").exists():
            write_json_atomic(stage/"remote.json", result)
            (stage/"remote.json").rename(target/"remote.json")
        for sub in missing:
            (stage/sub).rename(target/sub)
    check_cache(target, result, complete=True)


def collect(run, job, path, apply=False):
    run, job = run.resolve(), job.resolve()
    with run_lock(run):
        target, plan, _ = inputs(run, job)
        require(canonical(read_json(job/"promotion.json")) == canonical(plan)
                and all(sha(job/k) == v for k, v in plan["models"].items()), "stale job or model")
        result = read_json(path)
        decision, _ = replay(plan, result)
        reports, missing = check_cache(target, result)
        print(decision)
        for player in (B, "random", "material"):
            rows = [item for item in result["reports"] if item["report"]["b"] == player]
            if rows:
                print(player, "seconds", sum(item["seconds"] for item in rows),
                      "scores", [item["report"]["a_score"] for item in rows])
        if apply:
            publish(target, result, reports, missing)
            print(f"Cache verified. Resume loop.py --until-gen {plan['generation']}.")
        else:
            print("Preview only. No reports imported.")
        return decision


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(dest="action", required=True)
    for name in ("prepare", "collect"):
        cmd = modes.add_parser(name)
        cmd.add_argument("--run", required=True, type=Path)
        cmd.add_argument("--job", required=True, type=Path)
    cmd.add_argument("--result", required=True, type=Path)
    cmd.add_argument("--apply", action="store_true")
    cmd = modes.add_parser("worker")
    cmd.add_argument("--bundle", required=True, type=Path)
    cmd.add_argument("--out", required=True, type=Path)
    cmd.add_argument("--engine", default=ENGINE_BIN, type=Path)
    args = cli.parse_args(argv)
    try:
        if args.action == "prepare":
            prepare(args.run, args.job)
        elif args.action == "collect":
            collect(args.run, args.job, args.result, args.apply)
        else:
            worker(args.bundle.resolve(), args.out.resolve(), args.engine)
    except (ValueError, KeyError, TypeError, OSError, LoopLockError, subprocess.SubprocessError) as e:
        print(f"promotion: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
