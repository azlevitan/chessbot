"""Regression tests for interrupted comparison exports."""
import shutil
import subprocess
from pathlib import Path

import pytest

import candidates
import experiment
from run_layout import generation_dir, read_json, write_json_atomic


def test_recovery_update_keeps_all_inputs_frozen(monkeypatch):
    base = "a19b4a04ef21c606e1ad68602d0069a292cf08aa"
    plan = dict(revision=base, seed=4)
    fresh = dict(plan, revision="b" * 40)
    paths = ["pipeline/candidates.py", "training/trial_diagnostics.py"]

    def git(args, **kwargs):
        if args[1] == "show":
            return base
        return "\0".join(paths) + "\0"

    monkeypatch.setattr(subprocess, "check_output", git)
    experiment.verify_plan(plan, fresh)
    assert plan["revision"] == base
    with pytest.raises(ValueError, match="inputs changed"):
        experiment.verify_plan(plan, dict(fresh, seed=8))
    paths.append("training/train.py")
    with pytest.raises(ValueError, match="source changed"):
        experiment.verify_plan(plan, fresh)


def test_failed_export_retains_only_verified_training(tmp_path, ci_tiny_bootstrap, monkeypatch):
    run, work = ci_tiny_bootstrap, tmp_path
    initial = generation_dir(run, 0)
    plan = dict(run=str(run), config={"train": {"steps": 20}}, incumbent=0,
                human=["example"], extra=[], replay=["example"], trials={"B": [6, 0.1]},
                holdout="holdout", seed=4)
    real = candidates.training_process
    calls = []

    def process(script, *args):
        calls.append(script)
        if script == "train.py":
            stage = Path(args[args.index("--out") + 1]).parent
            shutil.copyfile(initial/"model.pt", stage/"model.pt")
            write_json_atomic(stage/"train.json", dict(blocks=6, steps=20))
            (stage/"train_history.jsonl").write_text("{}\n")
        elif script == "export_onnx.py" and calls.count(script) == 1:
            # Simulate failure after writing a real graph. Even a passing
            # diagnostic cannot turn an exporter failure into a receipt.
            shutil.copyfile(initial/"model.onnx", args[args.index("--out") + 1])
            raise subprocess.CalledProcessError(1, script)
        else:
            real(script, *args)

    monkeypatch.setattr(candidates, "training_process", process)
    with pytest.raises(subprocess.CalledProcessError):
        candidates.train_one(work, plan, "B")
    pending = work/"B.pending"
    assert not (work/"B").exists()
    assert not (pending/"model.onnx").exists() and not (pending/"receipt.json").exists()
    report = read_json(pending/"parity.json")
    assert report["diagnostic_only"]
    assert set(report["cases"]) == {"random-1", "random-7", "real-1", "real-7", "real-32"}
    for group in report["cases"].values():
        assert group["torch_vs_onnx"]["summary"]["passed"]
        assert group["fp64_vs_onnx"]["batches"][0]["heads"]["policy_logits"]["raw_max_abs_error"] >= 0
    with pytest.raises(ValueError, match="pending checkpoint changed"):
        candidates.train_one(work, dict(plan, seed=7), "B")
    model = pending/"model.pt"
    model.write_bytes(b"changed")
    with pytest.raises(ValueError, match="pending checkpoint changed"):
        candidates.train_one(work, plan, "B")
    shutil.copyfile(initial/"model.pt", model)
    candidates.train_one(work, plan, "B")
    assert not pending.exists()
    assert candidates.checked(work, plan, "B")["files"]["model.pt"] == report["checkpoint"]
    assert calls == ["train.py", "export_onnx.py", "trial_diagnostics.py", "export_onnx.py"]
