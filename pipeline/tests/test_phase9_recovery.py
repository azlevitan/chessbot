"""Frozen study recovery must preserve inputs, treatment order and publication gates."""
import subprocess
import shutil

import pytest

import candidates
import experiment
import phase9_recovery as recovery
import replication
import scorecard
from run_layout import REPO_ROOT, read_json, write_json_atomic, generation_dir
from test_extended_experiments import base, write_trial


def pend(work, plan, name):
    path = work / f"{name}.pending"
    (work / name).rename(path)
    (path / "receipt.json").unlink()
    (path / "model.onnx").unlink()
    write_json_atomic(path / "trained.json", candidates.training_record(path, plan, name))
    return path


def test_inventory_withholds_all_comparisons_and_checks_pending(tmp_path):
    work = tmp_path / "seed"
    plan = base(tmp_path)
    replication.publish(work, plan)
    for name in "AH":
        write_trial(work, plan, name, .02)
    pending = pend(work, plan, "H")
    write_json_atomic(work/"E.failed.json", dict(candidate="E", plan=candidates.signature(plan), exit_code=1))
    out = tmp_path/"inventory"
    assert experiment.main(["scorecard", "--work", str(work), "--partial", "--out", str(out)]) == 0
    report = read_json(out/"scorecard.json")
    assert {r["candidate"]: r["status"] for r in report["inventory"]} == {
        "A": "published", "H": "pending", "E": "training failed", "I": "unstarted"}
    assert report["trials"][1]["model_sha256"] is None
    assert report["trials"][1]["selfplay_brier_gain"] == pytest.approx(.02)
    assert all(not report[k] for k in ("summary", "effects", "paired_deltas", "confirmation_summary"))
    assert "pending" in (out/"index.html").read_text()
    with pytest.raises(FileNotFoundError):
        scorecard.analyze([work])
    with pytest.raises(ValueError, match="partial"):
        scorecard.analyze([work], factorial=list("AEHI"), partial=True)
    (pending/"train.json").write_text("{}")
    with pytest.raises(ValueError, match="checkpoint changed"):
        scorecard.analyze([work], partial=True)


def test_dry_run_then_publish_real_exports_no_training(tmp_path, ci_tiny_bootstrap, monkeypatch):
    work = tmp_path/"seed"
    plan = dict(base(tmp_path), run=str(ci_tiny_bootstrap),
                holdout=str(ci_tiny_bootstrap/"supervised_val"))
    replication.publish(work, plan)
    for name in "AH":
        write_trial(work, plan, name, .02)
        for file in ("model.pt", "model.onnx"):
            shutil.copyfile(generation_dir(ci_tiny_bootstrap, 0)/file, work/name/file)
        write_json_atomic(work/name/"receipt.json", candidates.receipt(work/name, plan, name))
    pending = pend(work, plan, "H")
    original = read_json(work/"A/receipt.json")
    frozen = {work: plan}
    monkeypatch.setattr(candidates, "train_pending", lambda *args: pytest.fail("retrained"))
    recovery.exports(frozen, False)
    assert pending.exists() and not (work/"H").exists()
    recovery.exports(frozen, True)
    assert candidates.checked(work, plan, "H")["files"]["model.pt"] == original["files"]["model.pt"]
    assert not pending.exists() and not (work/"E").exists()
    recovery.exports(frozen, True)
    assert candidates.checked(work, plan, "A") == original


def test_compatible_frozen_replication(tmp_path, monkeypatch):
    plan = base(tmp_path)
    recipes = REPO_ROOT/"docs/phase9_recipes.json"
    plan.update(revision=recovery.BASE, recipes=read_json(recipes))
    root = tmp_path/"updates"
    plans = replication.prepare(root, plan, [7, 8, 9], validation_steps=500)
    before = {w: (w/"plan.json").read_bytes() for w in plans}
    revision = "b"*40
    current = dict(plan, revision=revision)
    def git(command, *args):
        return {"merge-base": recovery.BASE.encode(), "rev-parse": revision.encode(), "status": b""}[command]
    monkeypatch.setattr(recovery, "git", git)
    monkeypatch.setattr(recovery, "source_digest", lambda rev: read_json(recovery.RELEASE)["source_sha256"])
    monkeypatch.setattr(candidates, "freeze", lambda *args, **kwargs: current)
    monkeypatch.setattr(experiment, "read_run_json", lambda run: {})
    monkeypatch.setattr(experiment, "validate_state", lambda state: None)
    run = tmp_path/"run"
    run.mkdir()
    args = ["replicate", "--work", str(root), "--run", str(run), "--recipes", str(recipes),
            "--seeds", "7", "8", "9", "--validation-steps", "500"]
    assert experiment.main(args + ["--plan-only"]) == 1
    args.append("--recover-phase9")
    assert experiment.main(args + ["--plan-only"]) == 0
    assert experiment.main(args + ["--plan-only", "--compute-seconds", "1200"]) == 1
    current["checkpoint"] = "changed"
    assert experiment.main(args + ["--plan-only"]) == 1
    current["checkpoint"] = plan["checkpoint"]
    calls = []
    def train(work, saved, names):
        name, = names
        calls.append((saved["seed"], name))
        assert saved["revision"] == recovery.BASE
        if name == "H":
            write_trial(work, saved, name, .01)
            pend(work, saved, name)
            raise candidates.ExportFailure(1, "export")
    monkeypatch.setattr(experiment, "train", train)
    assert experiment.main(args + ["--continue-on-export-error"]) == 1
    assert calls == [(seed, n) for seed, names in zip([7,8,9], ["AEHI","EHIA","HIAE"]) for n in names]
    for w in plans:
        assert (w/"plan.json").read_bytes() == before[w]
        assert read_json(w/"phase9-recovery.json")["recovery"] == revision
    monkeypatch.setattr(recovery, "source_digest", lambda rev: "unknown")
    assert experiment.main(args + ["--plan-only"]) == 1


def test_existing_replicates_cannot_create_missing_plans(tmp_path):
    root = tmp_path/"missing"
    with pytest.raises(ValueError, match="original plans"):
        replication.prepare(root, base(tmp_path), [7], existing=True)
    assert not root.exists()


def test_training_error_propagates_and_records_status(tmp_path, monkeypatch):
    plan = base(tmp_path)
    def fail(*args):
        raise subprocess.CalledProcessError(1, "train")
    monkeypatch.setattr(candidates, "train_pending", fail)
    with pytest.raises(subprocess.CalledProcessError):
        candidates.train_one(tmp_path, plan, "A")
    assert scorecard.status(tmp_path, plan, "A") == "training failed"
