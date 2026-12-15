"""Isolate exploratory matches from the normal candidate and selection paths."""
from pathlib import Path
import shutil
import tempfile

import candidates
from elite import sha
from run_layout import read_json, write_json_atomic
from shards import require
from stage_support import training_process


def model_for(work, plan, name, tmp, results):
    if (work / name).exists():
        digest = candidates.checked(work, plan, name)["files"]["model.onnx"]
        return work / name / "model.onnx", digest
    pending = work / f"{name}.pending"
    require(name in plan["trials"] and not pending.is_symlink(), "invalid pending trial")
    record = read_json(pending / "trained.json")
    require(record == candidates.training_record(pending, plan, name), "pending training changed")
    previous = read_json(pending / "parity.json")
    require(previous.get("diagnostic_only") is True and
            previous["checkpoint"] == record["files"]["model.pt"], "missing matching diagnostic")
    path = tmp / name
    training_process("screen_probe.py", "--checkpoint", pending / "model.pt",
                     "--human", Path(plan["run"]) / "supervised_val",
                     "--holdout", plan["holdout"], "--directory", path)
    graph = path / "screen-only.onnx"
    checks = read_json(path / "checks.json")
    digest = sha(graph)
    require(checks["diagnostic_only"] is True and
            checks["checkpoint"] == previous["checkpoint"] and
            checks["onnx"] == digest == previous["onnx"], "diagnostic model changed")
    shutil.copyfile(path / "checks.json", results / f"{name}-checks.json")
    return graph, digest


def run(screen, engine, work, plan, pairs, games):
    results = Path(tempfile.mkdtemp(prefix="screen-only-", dir=work))
    print(f"Exploratory matches only. Results in {results}", flush=True)
    with tempfile.TemporaryDirectory(dir=results) as root:
        models = {name: model_for(work, plan, name, Path(root), results)
                  for name in dict.fromkeys("".join(pairs))}
        write_json_atomic(results / "inputs.json", dict(
            diagnostic_only=True, plan=candidates.signature(plan),
            models={name: item[1] for name, item in models.items()}))
        for pair in dict.fromkeys(pairs):
            screen(engine, work, plan, pair, games, diagnostic=models, results=results)
