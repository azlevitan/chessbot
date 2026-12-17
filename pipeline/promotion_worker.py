"""Single GPU promotion worker. Each complete report replaces the durable checkpoint."""
import fcntl
from pathlib import Path
import shutil
import tempfile
import time
from types import SimpleNamespace

from elite import sha
import evaluate
from promotion import A, B, replay, seal, validate_job
from run_layout import read_json, write_json_atomic
from shard_worker import parity
from shards import require


def load_bundle(bundle, work):
    job = read_json(bundle / "promotion.json")
    validate_job(job)
    for name in (A, B):
        model = bundle / name
        require(model.is_file() and 0 < model.stat().st_size <= 256 * 2**20, "missing or oversized ONNX")
        shutil.copyfile(model, work/name)
        require(sha(work/name) == job["models"][name], f"{name} changed")
    return job


def verify(engine, job, work):
    verified = {}
    for name in (A, B):
        with tempfile.TemporaryDirectory(dir=work) as directory:
            path = Path(directory)
            (path / "model.onnx").symlink_to(work/name)
            rows = parity(engine, path, job["opts"]["infer_batch"], job["opts"]["threads"])
            verified[name] = dict(sha256=job["models"][name], rows=rows)
    return verified


def play(engine, job, work, pending):
    opponent, index, games = pending
    directory = work / ("match" if opponent == B else opponent)
    directory.mkdir(exist_ok=True)
    args = SimpleNamespace(**job["opts"], engine=str(engine), a=A, b=opponent, out_dir=directory)
    started, clock = time.time(), time.monotonic()
    evaluate._block(args, index, games, cwd=work)
    return dict(report=read_json(directory / f"block_{index:02d}.json"),
                started_unix=started, seconds=time.monotonic() - clock)


def worker(bundle, out, engine):
    engine = engine.resolve(strict=True)
    out.mkdir(parents=True, exist_ok=True)
    require(not out.is_relative_to(bundle), "keep the worker checkpoint outside the bundle")
    path = out / "promotion-result.json"
    require(not any(p.is_symlink() for p in (path, path.with_suffix(".lock"), out / (path.name + ".tmp"))),
            "unexpected checkpoint link")
    with path.with_suffix(".lock").open("a") as lock, tempfile.TemporaryDirectory() as directory:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        work = Path(directory).resolve()
        job = load_bundle(bundle, work)
        reports = []
        if path.exists():
            saved = read_json(path)
            decision, pending = replay(job, saved, partial=True)
            if pending is None:
                print("Already complete", decision, flush=True)
                return path
            reports = saved["reports"]
        # Repeat both profile checks before any more games in a new runtime.
        verified = verify(engine, job, work)
        result = seal(job, verified, reports)
        decision, pending = replay(job, result, partial=True)
        while pending is not None:
            print("Starting opponent, block, games", *pending, flush=True)
            reports.append(play(engine, job, work, pending))
            result = seal(job, verified, reports)
            decision, pending = replay(job, result, partial=True)
            write_json_atomic(path, result)
            print(f"Saved {len(reports)} reports in {path}", flush=True)
        print(decision, flush=True)
        return path
